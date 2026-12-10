"""Join the native PTO MLIR, TIR source spans and board PCs of one build."""
import json
import re
from pathlib import Path

from capture_source import _capture_pair, _number, _sha
from capture_tilelang_pto import TIR_OPS
from tilelang_pto_pc import sites


def read_plan(log, capacities):
    arenas = {"l1": ["L1"], "l0a": ["L0A"], "l0b": ["L0B"], "l0c": ["L0C"], "shmem": ["UB0", "UB1"]}
    buffers = {}
    banks = []
    for line in log.splitlines():
        arena = re.search(r"Merged Buffer Name: buf_dyn_(\w+)", line)
        if arena:
            banks = arenas[arena[1]]
        if "End of Memory Allocation Plan." in line:
            banks = []
        match = re.search(r"Buffer: (\w+) \(Type: [^)]+\), Start Offset: (\d+), Size: (\d+) bytes", line)
        if not banks or not match:
            continue
        name, start, size = match[1], int(match[2]), int(match[3])
        if name in buffers or size <= 0 or any(start + size > capacities[mem] * 1024 for mem in banks):
            raise ValueError(f"Invalid or duplicated allocation {name}")
        buffers[name] = (banks, start, size)
    if not buffers:
        raise ValueError("Missing MergeUBAllocations placement records")
    return buffers


def export(args, pcs):
    root = args.pto_build
    hashes = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for name in ("build.log", "kernel.mlir", "kernel.aibin", "tir-sites.json"):
        if hashes.get(name) != _sha(root / name):
            raise ValueError(f"Compiler capture digest mismatch: {name}")
    mlir = root / "kernel.mlir"
    elf, base_file = _capture_pair(args.trace_dir.resolve())
    digest, ir_digest = _sha(elf), _sha(mlir)
    base = _number(base_file.read_text(encoding="utf-8").strip(), "capture base")
    tir = json.loads((root / "tir-sites.json").read_text(encoding="utf-8"))
    verified = json.loads(args.pc_map.read_text(encoding="utf-8"))
    if (_sha(root / "kernel.aibin") != digest or
            any(meta["binarySha256"] != digest or meta["mlirSha256"] != ir_digest for meta in (tir, verified))):
        raise ValueError("Board, PTO compiler evidence and verified PC map must match")
    lines = mlir.read_text(encoding="utf-8").splitlines()
    evidence = native_evidence(lines, tir)
    sources = {p: dict(fileName=Path(p).name, lines=src, irToSource={}) for p, src in tir["sources"].items()}
    positions = {n: row["source"] for n, row in evidence.items() if "source" in row}
    for key, position in tir.get("statementSources", {}).items():
        line = int(key)
        if line in positions and positions[line] != position:
            raise ValueError(f"Conflicting TIR source positions at MLIR line {line}")
        positions[line] = position
    for line, (path, number) in positions.items():
        if path not in sources or not 1 <= number <= len(sources[path]["lines"]) or not 1 <= line <= len(lines):
            raise ValueError(f"Invalid TIR source position at MLIR line {line}")
        sources[path]["irToSource"][line] = number
    main = next((p for p in sources if Path(p).name == "core.py"), next(iter(sources)))
    primary = sources.pop(main)
    primary.update(frontend="TileLang", relatedFiles=list(sources.values()))
    locations = {}
    fused_locations = {}
    for core, points in pcs.items():
        offsets = verified["offsets"]["aic" if core == "AIC-0" else "aiv"]
        locations[core] = {hex(pc): offsets[hex(pc - base)] for pc in points if hex(pc - base) in offsets}
        if core.startswith("AIV"):
            groups = verified.get("fusedVectorScopes", {})
            fused_locations[core] = {hex(pc): groups[hex(pc-base)] for pc in points if hex(pc-base) in groups}
            locations[core].update({pc: group[0] for pc, group in fused_locations[core].items()})
    table = dict(kernel=args.kernel, irFileName=mlir.name, codeKind="mlir", irTextLines=lines,
                 kernelSource=primary, locations=locations, fusedVectorScopes=fused_locations,
                 source=dict(loadAddress=hex(base), profiledBinarySha256=digest, mlirSha256=ir_digest,
                             method="PTOAS offline single-site substitution; TIR source spans"))
    return table, evidence


def native_evidence(lines, tir):
    native = [(i + 1, name) for i, _, name, _ in sites(lines) if name in {*TIR_OPS.values(), "vecscope"}]
    if [name for _, name in native] != [row["kind"] for row in tir["sites"]]:
        raise ValueError("Pre-allocation TIR and native PTO operation sequences differ")
    return dict(zip((n for n, _ in native), tir["sites"]))


def vector_operands(core, lines, evidence, plan):
    """Resolve even scopes absent from the original timeline, using the compiler's bank layout."""
    bank = "UB" + core[-1]
    spans = []
    for line in lines:
        row = evidence.get(line, {})
        if row.get("kind") != "vecscope":
            raise ValueError(f"Missing compiler evidence for VF scope {line}")
        footprints = {(r["name"], r["mode"]): r for r in row.get("vectorRegions", [])}
        for arg in row["operands"]:
            prefix = bank + "/" + arg["name"]
            slots = [p for p in plan if p["bufId"] == prefix or p["bufId"].startswith(prefix + "[")]
            if not slots:
                continue
            start = int(min(p["offsetKiB"] for p in slots) * 1024)
            end = int(max(p["offsetKiB"] + p["sizeKiB"] for p in slots) * 1024)
            for mode, direction in ((1, "read"), (2, "write")):
                if not arg["mode"] & mode:
                    continue
                op = dict(mem=bank, buffer=arg["name"], direction=direction, baseBytes=start,
                          sizeBytes=end-start, scopeFootprint=True)
                region = footprints.get((arg["name"], mode))
                if region:
                    width = region["bytes"]
                    reach = width + (region.get("burstCount", 1) - 1) * region.get("strideBytes", 0)
                    if width <= 0 or any(x < 0 or start + x + reach > end for x in region["offsets"]):
                        raise ValueError(f"VF footprint exceeds {prefix}")
                    op.update(accessBytes=width, starts=[start + x for x in region["offsets"]])
                    for field in ("burstCount", "strideBytes"):
                        if field in region:
                            op[field] = region[field]
                if op not in spans:
                    spans.append(op)
    return spans


def fused_scope_text(lines):
    return "pto.vecscope × " + str(len(lines)) + " (MLIR " + ", ".join(map(str, lines)) + ")"


def dma_geometry(lines, line, row):
    """Decode constant sizes only where the native shape agrees with the TIR access region."""
    kind = row["kind"]
    if kind not in ("mte_ub_l1", "mad", "mte_l0c_ub", "mte_ub_gm"):
        return {}
    instruction = lines[line - 1].strip()
    args = re.findall(r"%[\w]+", instruction.split(" : ")[0])
    constants = {}
    for text in reversed(lines[max(0, line - 16):line - 1]):
        # Stop at a region boundary. The generated PTO constants immediately precede the op.
        if "{" in text or "}" in text:
            break
        m = re.fullmatch(r"\s*(%\w+) = pto.constant (\d+) : i64", text)
        if m:
            constants.setdefault(m[1], int(m[2]))
    values = [constants.get(arg) for arg in args]
    result = {}
    for op in row["operands"]:
        size, width = op.get("extent"), op["elementBytes"]
        if not size or not width:
            continue
        if kind == "mte_ub_l1" and len(values) == 6 and all(n is not None for n in values[2:]):
            blocks, count, read_gap, write_gap = values[2:]
            length = blocks * 32
            stride = length + (read_gap if op["mode"] == 1 else write_gap) * 32
            if count > 0 and length > 0 and (count - 1) * stride + length == size:
                result[op["name"]] = dict(accessBytes=length, burstCount=count, strideBytes=stride)
        elif kind == "mad" and len(values) == 6 and all(values[3:]):
            m, n, k = values[3:]
            # Native operand order is A, B, C. TIR's first access pointer is the accumulator.
            shapes = (m * n, m * k, k * n)
            idx = row["operands"].index(op)
            if idx < 3 and shapes[idx] * width == size:
                result[op["name"]] = dict(accessBytes=size)
        elif kind == "mte_l0c_ub" and "dst_mode(split_m), nz2nd" in instruction and len(values) == 6:
            m, n, src_stride, dst_stride = values[2:]
            if m and n and m % 2 == 0 and m == src_stride and n == dst_stride:
                expected = m * n * width // (2 if op["mode"] == 2 else 1)
                if size == expected:
                    result[op["name"]] = dict(accessBytes=size)
        elif kind == "mte_ub_gm" and len(values) == 7 and values[3] == 1 and values[2] == size:
            result[op["name"]] = dict(accessBytes=size)
    return result


def gm_operand_name(row, mnemonic):
    if row["kind"] == "mte_gm_l1_frac" and mnemonic.startswith("MOV_OUT_TO_L1"):
        mode = 1
    elif row["kind"] == "mte_ub_gm" and mnemonic.startswith("MOV_UB_TO_OUT"):
        mode = 2
    else:
        return None
    names = {op["name"] for op in row["operands"] if op["mode"] == mode}
    return next(iter(names)) if len(names) == 1 else None


def attach_memory(root, compiler, records, evidence):
    capacities = json.loads(Path(__file__).with_name("memory-capacities.json").read_text(encoding="utf-8"))["ascend950"]
    buffers = read_plan((root / "build.log").read_text(encoding="utf-8"), capacities)
    slots = {name: size for name, (_, _, size) in buffers.items()}
    matrix_inputs = {}
    for row in evidence.values():
        for op in row["operands"]:
            name, step = op["name"], op.get("extent", 0)
            if row["kind"] in ("mte_l1_l0a", "mte_l1_l0b") and op["mode"] == 1:
                matrix_inputs.setdefault(name, set()).add("A" if row["kind"] == "mte_l1_l0a" else "B")
            if name not in slots or not step or row["kind"] == "mte_ub_l1":
                continue
            size = buffers[name][2]
            if size % step == 0 and op["offsets"] == list(range(0, size, step)):
                slots[name] = min(step, slots[name])

    ids = {}
    plan = compiler["memoryPlan"]
    for name, (banks, base, size) in buffers.items():
        step = slots[name]
        for bank in banks:
            stream = {"L0A": "A", "L0B": "B", "L0C": "C"}.get(bank, "Tmp")
            if bank == "L1" and len(matrix_inputs.get(name, ())) == 1:
                stream, = matrix_inputs[name]
            for off in range(0, size, step):
                label = name if step == size else f"{name}[{off // step}]"
                buf_id = f"{bank}/{label}"
                ids[name, bank, off] = buf_id
                plan.append(dict(bufId=buf_id, mem=bank, stream=stream, offsetKiB=(base + off) / 1024, sizeKiB=step / 1024))
    plan.sort(key=lambda p: (p["mem"], p["offsetKiB"], p["bufId"]))
    pc_rows = {(b["coreId"], b["pc"]): b["irLine"] for b in compiler["pcToIrMap"]}
    for binding in compiler["pcToIrMap"]:
        row = evidence.get(binding["irLine"])
        if row and row["kind"] == "mte_gm_l1_frac":
            streams = {stream for op in row["operands"] if op["mode"] == 2
                       for stream in matrix_inputs.get(op["name"], ())}
            if len(streams) == 1:
                binding["streamHint"], = streams
    geometry = {line: dma_geometry(compiler["irTextLines"], line, row) for line, row in evidence.items()}
    # A merged store PC can lack a unique IR line. Use local operands only if *every*
    # native UB-to-GM site agrees on the same local buffer, offset and byte footprint.
    stores = [line for line, row in evidence.items() if row["kind"] == "mte_ub_gm"]
    store_inputs = [[(op, geometry[line].get(op["name"])) for op in evidence[line]["operands"]
                     if op["mode"] == 1 and op["name"] in buffers] for line in stores]
    store_outputs = {op["name"] for line in stores for op in evidence[line]["operands"] if op["mode"] == 2}
    shared_store = (stores[0] if store_inputs and store_inputs[0] and
                    all(item == store_inputs[0] for item in store_inputs) else None)
    details = {}
    for rec in records:
        key = rec["coreId"], pc_rows.get((rec["coreId"], rec["pc"]))
        shared = key[1] is None and rec["coreId"].startswith("AIV") and rec["mnemonic"].startswith("MOV_UB_TO_OUT")
        if shared and shared_store:
            key = key[0], shared_store
        row = evidence.get(key[1])
        if not row:
            continue
        if key not in details:
            reads, writes, hints, addresses = [], [], [], []
            vf_regions = {(v["name"], v["mode"]): v for v in row.get("vectorRegions", [])}
            for op in row["operands"]:
                name = op["name"]
                if name not in buffers:
                    continue
                banks, base, size = buffers[name]
                for bank in banks:
                    if bank.startswith("UB") and key[0].startswith("AIV") and bank[-1] != key[0][-1]:
                        continue
                    for mode, direction, targets in ((1, "read", reads), (2, "write", writes)):
                        if not op["mode"] & mode:
                            continue
                        offsets = op.get("offsets", [])
                        item = dict(mem=bank, direction=direction, buffer=name, baseBytes=base, sizeBytes=size)
                        vf_region = vf_regions.get((name, mode))
                        if vf_region:
                            offsets = vf_region["offsets"]
                            span = vf_region["bytes"] + (vf_region.get("burstCount", 1) - 1) * vf_region.get("strideBytes", 0)
                            if any(off + span > size for off in offsets):
                                raise ValueError(f"VF footprint exceeds {bank}/{name}")
                            item.update(accessBytes=vf_region["bytes"], scopeFootprint=True)
                            if "burstCount" in vf_region:
                                item.update(burstCount=vf_region["burstCount"], strideBytes=vf_region["strideBytes"])
                        if offsets:
                            if any(off < 0 or off >= size for off in offsets):
                                raise ValueError(f"Operand starts outside {bank}/{name}: {offsets}")
                            item["starts"] = [base + x for x in offsets]
                        # These matrix transfers cover a packed tile. For strided ND2NZ stores
                        # the TIR extent includes holes, and a vector scope can contain many accesses.
                        extent = op.get("extent")
                        if row["kind"] in ("mte_gm_l1_frac", "mte_l1_l0a", "mte_l1_l0b") and extent and offsets:
                            if any(off + extent > size for off in offsets):
                                raise ValueError(f"Tile exceeds {bank}/{name}")
                            item["accessBytes"] = extent
                        if offsets and name in geometry[key[1]]:
                            shape = geometry[key[1]][name]
                            span = shape["accessBytes"] + (shape.get("burstCount", 1) - 1) * shape.get("strideBytes", 0)
                            if any(off + span > size for off in offsets):
                                raise ValueError(f"DMA footprint exceeds {bank}/{name}")
                            item.update(shape)
                        if item not in addresses:
                            addresses.append(item)
                        hint = dict(mem=bank, direction=direction)
                        if len(offsets) == 1:
                            hint["offsetBytes"] = base + offsets[0]
                            region = ids.get((name, bank, offsets[0]))
                            if region and op.get("extent") == slots[name] and row["kind"] != "mte_ub_l1":
                                targets.append(region)
                        if hint not in hints:
                            hints.append(hint)
            details[key] = dict(memoryOperands=dict(reads=reads, writes=writes), localAccessHints=hints)
            details[key]["addresses"] = addresses
        detail = details[key]
        name = gm_operand_name(row, rec["mnemonic"])
        if name and (not shared or store_outputs == {name}):
            rec["gmOperandName"] = name
        if shared:
            compiler.setdefault("operandAddressesByPc", {}).setdefault(key[0], {})[rec["pc"]] = detail["addresses"]
        else:
            compiler.setdefault("operandAddresses", {}).setdefault(key[0], {})[str(key[1])] = detail["addresses"]
        rec.update(memoryOperands=detail["memoryOperands"], localAccessHints=detail["localAccessHints"])
    compiler["memorySource"] = dict(method="MergeUBAllocations 字节偏移与大小；固定完整槽按已采集读写回放，循环寻址显示候选起点。")
