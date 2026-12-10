"""Run a recorded device ABI on the selected NPU, optionally appending the probe tensor."""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import struct
import re
from collections import defaultdict

from tilelang_address_probe import SSA, context, entry


def pack_args(fields):
    result = bytearray()
    for fmt, value in fields:
        size = struct.calcsize("<" + fmt)
        result.extend(bytes(-len(result) % max(size, 4)))
        result.extend(struct.pack("<" + fmt, value))
    result.extend(bytes(-len(result) % 8))
    return bytes(result)


SCALARS = {"i8": "b", "ui8": "B", "i16": "h", "ui16": "H", "i32": "i", "ui32": "I",
           "i64": "q", "ui64": "Q", "f32": "f", "f64": "d", "index": "q"}


def normalize_launch(layout, types, directory):
    arguments = layout["args"]
    for key, minimum in (("blocks", 1), ("dynamicUbBytes", 0), ("device", 0)):
        value = layout.get(key, None if key == "blocks" else 0)
        if type(value) is not int or not minimum <= value < 2**32:
            raise ValueError(f"Invalid launch parameter: {key}")
    if len(arguments) != len(types):
        raise ValueError("Argument count differs from the native PTO entry")
    for i, (typ, arg) in enumerate(zip(types, arguments)):
        if arg.get("type", typ) != typ:
            raise ValueError(f"Native type mismatch for argument {i}")
        if not typ.startswith("!pto.ptr"):
            if typ not in SCALARS or arg.get("value") is None or arg.get("output"):
                raise ValueError(f"Unsupported or missing scalar argument {i}: {typ}")
            pack_args([(SCALARS[typ], arg["value"])])
            continue
        if "file" in arg:
            file = (directory / arg["file"]).resolve()
            actual = file.stat().st_size
            if arg.get("bytes") is None:
                arg["bytes"] = actual
            if actual != arg["bytes"]:
                raise ValueError(f"Input length differs from argument size: {file}")
            arg["file"] = str(file)
        size = arg.get("bytes")
        if not typ.endswith(", gm>") or type(size) is not int or size <= 0:
            raise ValueError(f"Expected a sized GM argument for {typ}")
        if "alias" in arg:
            other, offset = arg["alias"], arg.get("offset", 0)
            if (type(other) is not int or not 0 <= other < i or "file" in arg or
                    not types[other].startswith("!pto.ptr") or type(offset) is not int or
                    not 0 <= offset <= arguments[other]["bytes"] - size):
                raise ValueError(f"Invalid alias extent for argument {i}")
        elif "offset" in arg:
            raise ValueError(f"Byte offsets require an alias at argument {i}")
        elif not ("file" in arg or arg.get("output") or arg.get("zero")):
            raise ValueError(f"Provide the original input file or declare zero initialization for argument {i}")
    if not any(a.get("output") for a in arguments):
        raise ValueError("Mark at least one result tensor as output")


def launch_gm_allocations(source, layout, evidence):
    """Join a TIR tensor name to the actual allocation through its native entry argument."""
    lines = source["compilerDump"]["irTextLines"]
    head, types = entry(lines, source["kernelName"])
    args = re.findall(rf"({SSA})\s*:", lines[head].split(" attributes ", 1)[0])
    names, peers = defaultdict(set), defaultdict(set)
    for line, row in evidence.items():
        if row["kind"] not in ("mte_gm_l1_frac", "mte_ub_gm"):
            continue
        read = row["kind"] == "mte_gm_l1_frac"
        operands = [op["name"] for op in row["operands"] if op["mode"] == (1 if read else 2)]
        operands_local = [op["name"] for op in row["operands"] if op["mode"] == (2 if read else 1)]
        pointers = re.match(rf"\s*pto\.mte_\w+ ({SSA}), ({SSA})", lines[line - 1])
        if not pointers or len(operands) != 1:
            continue
        pointer = pointers[1 if read else 2]
        try:
            defs, _, _ = context(lines, head, line - 1)
        except ValueError:
            continue  # The allocation size is still known for an unresolved argument.
        while match := re.match(rf"pto\.(?:addptr|castptr) ({SSA})\b", defs.get(pointer, "")):
            pointer = match[1]
        if pointer in args:
            names[pointer].add(operands[0])
            peers[pointer].update(operands_local)
    groups = {}
    inputs = 0
    for index, (arg, typ, spec) in enumerate(zip(args, types, layout["args"])):
        if not typ.endswith(", gm>") or "alias" in spec:
            continue  # An aliased argument did not allocate more GM.
        label = next(iter(names[arg])) if len(names[arg]) == 1 else arg
        if spec.get("output"):
            group = "GM_Out"
        else:
            group = ("GM_A", "GM_B", "GM_Y")[min(inputs, 2)]
            inputs += 1
        tensor = dict(name=label, sizeKiB=spec["bytes"] / 1024, stream="Unknown",
                      launchArgument=index, detail=f"启动参数 {arg} 分配 {spec['bytes']} B；逐次 DMA 的 GM 偏移未采集。")
        if len(peers[arg]) == 1 and len(names[arg]) == 1:
            tensor["localBuffer"] = next(iter(peers[arg]))
        groups.setdefault(group, dict(title="GM 输出" if spec.get("output") else "GM 输入",
                                      allocations=[]))["allocations"].append(tensor)
    return groups


def launch(root, mode):
    import torch
    import torch_npu  # Registers torch.npu.

    meta = json.loads((root / "launch.json").read_text())
    layout = meta["abi"]
    device = layout.get("device", 0)
    torch.npu.set_device(device)
    if mode == "probe":
        properties = getattr(torch.npu, "get_device_properties", None)
        try:
            cores = getattr(properties(device), "cube_core_num", None) if properties else None
        except (RuntimeError, NotImplementedError) as exc:
            print(f"Cube core count unavailable; skipping MTE2 order inference: {exc}")
            cores = None
        if isinstance(cores, int) and cores > 0:
            meta["cubeCores"] = cores
            (root / "launch.json").write_text(json.dumps(meta), encoding="utf-8")
    allocations, args, outputs = [], [], {}
    for i, (arg, typ) in enumerate(zip(layout["args"], meta["types"])):
        if typ.startswith("!pto.ptr"):
            size = arg["bytes"]
            if not isinstance(size, int) or size <= 0:
                raise ValueError(f"Invalid byte length for argument {i}")
            if "alias" in arg:
                other = arg["alias"]
                if type(other) is not int or not 0 <= other < i or allocations[other] is None:
                    raise ValueError(f"Invalid alias for argument {i}")
                start = arg.get("offset", 0)
                if not 0 <= start <= allocations[other].numel() - size or "file" in arg:
                    raise ValueError(f"Invalid alias extent for argument {i}")
                tensor = allocations[other].narrow(0, start, size)
            elif "file" in arg:
                raw = bytearray(Path(arg["file"]).read_bytes())
                if len(raw) != size:
                    raise ValueError(f"Input file size differs for argument {i}")
                tensor = torch.frombuffer(raw, dtype=torch.uint8).to(f"npu:{device}")
            else:
                tensor = torch.zeros(size, dtype=torch.uint8, device=f"npu:{device}")
            allocations.append(tensor)
            args.append(("Q", tensor.data_ptr()))
            if arg.get("output"):
                outputs[i] = tensor
        else:
            args.append((SCALARS[typ], arg["value"]))
            allocations.append(None)
    if not outputs:
        raise ValueError("Mark at least one tensor argument as output to compare the two launches")
    if mode == "probe":
        log = torch.full((meta["records"],), -1, dtype=torch.int64, device=f"npu:{device}")
        args.append(("Q", log.data_ptr()))
    # Use CANN's installed header for ABI-dependent launch configuration structures.
    launcher = C.CDLL(str(root / "launch.so")).probe_launch
    launcher.argtypes = [C.c_char_p, C.c_char_p, C.c_uint32, C.c_void_p, C.c_uint32, C.c_void_p, C.c_size_t]
    packed = pack_args(args)
    stream = torch.npu.current_stream().npu_stream
    status = launcher(str(root / (mode + ".aibin")).encode(), meta["symbol"].encode(), layout["blocks"],
                      stream, layout.get("dynamicUbBytes", 0), packed, len(packed))
    if status:
        raise RuntimeError(f"CANN launch failed: {status}")
    sums = {i: hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest() for i, t in outputs.items()}
    (root / (mode + "-outputs.json")).write_text(json.dumps(sums))
    if mode == "probe":
        (root / "readback.bin").write_bytes(log.cpu().numpy().tobytes())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("mode", choices=["baseline", "probe"])
    a = cli.parse_args()
    launch(a.root.resolve(), a.mode)
