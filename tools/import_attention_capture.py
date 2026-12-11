"""Enrich the attention bundle using core0 CAModel traces, GraphSyncSolver IR and board CSVs.

Usage: python tools/import_attention_capture.py CAPTURE_DIR attn_fwd_a3_bundle.json
CAPTURE_DIR contains core0.{cubecore0,veccore0,veccore1}.json, compile.log, Memory.csv and L2Cache.csv.
Optional pc-lines.json is produced by export_attention_lines.py from a matching debug build.
Optional ResourceConflictRatio.csv comes from the same board capture as Memory.csv.
For PC overhead counters, pass --instruction-profile OPPROF_DIR from a matching simulator run.
The trace and IR decoding here is specific to this FP16 32x128x128 kernel.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import struct
from pathlib import Path
from capture_pmu import l2_hit_rate, number

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("capture", type=Path)
parser.add_argument("target", type=Path)
parser.add_argument("--instruction-profile", type=Path)
args = parser.parse_args()
capture, target = args.capture, args.target
bundle = json.loads(target.read_text(encoding="utf-8"))
previous_triton = bundle.get("compilerDump", {}).get("tritonSource")
ir = (capture / "compile.log").read_text()
ub_sizes = {}
for line in ir.splitlines():
    cast = re.search(r'pointer_cast\(%c(\d+)_i64[^)]*\) : memref<([\dx]+)([fi])(\d+), #hivm.address_space<ub>', line)
    if cast:
        addr, shape, _, bits = cast.groups()
        size = math.ceil(math.prod(map(int, shape.rstrip("x").split("x"))) * int(bits) / 8)
        ub_sizes[int(addr)] = max(size, ub_sizes.get(int(addr), 0))

plan = {}
trace = []
clock_ghz = bundle["freqGHz"]
pipes = {"CUBE": "Cube", "VEC": "Vector", "SCALAR": "Scalar", "FIXP": "FixP",
         "MTE1": "MTE1", "MTE2": "MTE2", "MTE3": "MTE3"}

def decode_sync(name, detail, core):
    if name in ("SET_FLAG", "WAIT_FLAG"):
        src, dst, flag = re.search(r'PIPE:(\w+),TRIGGERPIPE:(\w+),FLAGID:(\d+)', detail).groups()
        return pipes[src if name == "SET_FLAG" else dst], dict(
            kind=name.lower(), srcPipe=pipes[src], dstPipe=pipes[dst], eventId=int(flag), rawDetail=detail)
    peers = ["AIV-0", "AIV-1"] if core == "AIC-0" else ["AIC-0"]
    if name == "SET_CROSS_CORE":
        pipe = pipes[re.search(r'PIPE:(\w+)', detail)[1]]
        control = int(re.search(r'XT:X\d+=(0x[\da-fA-F]+|0)', detail)[1], 0)
        if control & 0xff != 0x21:
            raise ValueError(f"Unexpected mixed-core synchronization mode: {detail}")
        flag, kind = control >> 8, "sync_block_set"
    elif name in ("WAIT_FLAG_DEV", "WAIT_FLAG_DEVI"):
        pipe = "Scalar"
        flag = int(re.search(r'(?:XT:X\d+=|UIMM:)(0x[\da-fA-F]+|0)', detail)[1], 0)
        kind = "sync_block_wait"
    else:
        return None
    return pipe, dict(kind=kind, flagId=f"FLAG_{flag}", peerCores=peers, rawDetail=detail)

for block, core, ub in (("cubecore0", "AIC-0", None), ("veccore0", "AIV-0", "UB0"), ("veccore1", "AIV-1", "UB1")):
    events = json.loads((capture / f"core0.{block}.json").read_text())["traceEvents"]
    lanes = {e["pid"]: e["args"]["name"] for e in events if e["ph"] == "M" and e["name"] == "process_name"}
    for event in events:
        if event.get("ph") != "X":
            continue
        name = event["name"]
        detail = event["args"]["detail"]
        regs = {k: int(v, 0) for k, v in re.findall(r'(X[DNM]):(?:X\d+=)?(0x[0-9a-fA-F]+|0)(?=,|X[DNMT]:|$)', detail)}
        reads, writes = [], []
        gm_access = None

        def operand(which, mem, addr, size, stream):
            key = f"{mem}/0x{addr:x}+{size}"
            plan[key] = dict(bufId=key, mem=mem, offsetKiB=addr / 1024, sizeKiB=size / 1024, stream=stream)
            which.append(key)

        def ub_operand(which, reg):
            addr = regs.get(reg)
            if addr is None:
                return
            # A vector instruction may address the interior of a planned tensor.
            # Show the containing allocation, not the instruction payload.
            bases = [b for b, size in ub_sizes.items() if b <= addr < b + size]
            if not bases:
                return
            base = max(bases)
            operand(which, ub, base, ub_sizes[base], "Tmp")

        sync = decode_sync(name, detail, core)
        lane = lanes.get(event["pid"])
        if sync:
            pipe, sync_op = sync
        elif lane in ("SCALAR", "SCALARLDST", "FLOWCTRL"):
            pipe = "Scalar"
        elif name == "MOV_OUT_TO_L1_MULTI_ND2NZ":
            pipe = "MTE2"
            # The two MMADs use FP16 Q/P (32x128) and K/V (128x128).
            rows = (regs["XM"] >> 16) & 0xffff
            assert rows in (32, 128)
            gm_access = dict(direction="read", address=regs["XN"], bytes=rows * 128 * 2)
            operand(writes, "L1", regs["XD"], rows * 128 * 2, "A" if rows == 32 else "B")
        elif name in ("LOAD_2D", "LOAD_L1_TO_DST_3DV2"):
            pipe = "MTE1"
            dest = re.search(r'Dst:(L0[AB])', detail)[1]
            size = (32 if dest == "L0A" else 128) * 128 * 2
            operand(reads, "L1", regs["XN"], size, dest[-1])
            operand(writes, dest, regs["XD"], size, dest[-1])
        elif name == "MMAD":
            pipe = "Cube"
            operand(reads, "L0A", regs["XN"], 8192, "A")
            operand(reads, "L0B", regs["XM"], 32768, "B")
            operand(writes, "L0C", regs["XD"], 16384, "C")
        elif name == "FIX_L0C_TO_DST":
            pipe = "FixP"
            gm_access = dict(direction="write", address=regs["XD"], bytes=32 * 128 * 4)
            operand(reads, "L0C", regs["XN"], 16384, "C")
        elif ub and name == "MOV_SRC_TO_DST_ALIGN":
            pipe = "MTE2" if "Dst:UB," in detail else "MTE3"
            # This capture uses single contiguous DMA bursts (zero source/destination stride).
            if (regs["XM"] & 0xffff) == 0x10 and re.search(r'XT:X\d+=0,', detail):
                reading = pipe == "MTE2"
                gm_access = dict(direction="read" if reading else "write",
                                 address=regs["XN" if reading else "XD"], bytes=regs["XM"] >> 16)
            ub_operand(writes if pipe == "MTE2" else reads, "XD" if pipe == "MTE2" else "XN")
        elif ub and (name.startswith("V") or name == "MOVEV") and regs:
            pipe = "Vector"
            ub_operand(writes, "XD")
            if name != "MOVEV":
                ub_operand(reads, "XN")
            if name in ("VADD", "VMUL", "VMAX", "VSUB", "VDIV", "VSEL", "VCMPV"):
                ub_operand(reads, "XM")
        else:
            continue
        if not sync and pipe != "Scalar" and not reads and not writes:
            continue
        start = round(event["ts"] * clock_ghz * 1000)
        end = round((event["ts"] + event["dur"]) * clock_ghz * 1000)
        record = dict(coreId=core, pipe=pipe, pc=event["args"]["pc_addr"], mnemonic=name,
                      startCycle=start, endCycle=end if sync or pipe == "Scalar" else max(start + 1, end), waitCycle=0)
        record["traceLane"] = lane
        if sync:
            record["syncOp"] = sync_op
            if name.startswith("WAIT") and "RealStallCycles" in event["args"]:
                record["realStallCycles"] = int(event["args"]["RealStallCycles"])
        else:
            record["memoryOperands"] = dict(reads=list(dict.fromkeys(reads)), writes=writes)
            if gm_access:
                record["gmAccess"] = gm_access
        trace.append(record)

trace.sort(key=lambda r: r["startCycle"])
origin = trace[0]["startCycle"]
for i, record in enumerate(trace):
    record["seq"] = i + 1
    record["startCycle"] -= origin
    record["endCycle"] -= origin

def core_rows(filename):
    with (capture / filename).open() as src:
        return [row for row in csv.DictReader(src) if row["block_id"] == "0"]

pmu = bundle["onChipPmu"]
pmu["blockId"] = 0
pmu.pop("resourceConflict", None)
conflicts = capture / "ResourceConflictRatio.csv"
if conflicts.exists():
    blocks = {}
    with conflicts.open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            values = {}
            for name, raw in row.items():
                if not name or not name.endswith("_ratio") or raw in ("", "NA", None):
                    continue
                ratio = float(raw)
                if not 0 <= ratio <= 1:
                    raise ValueError(f"Invalid {name} ratio: {raw}")
                values[name] = ratio
            cores = blocks.setdefault(int(row["block_id"]), {})
            sub = row["sub_block_id"]
            if sub in cores:
                raise ValueError(f"Duplicate PMU row for Block {row['block_id']} {sub}")
            cores[sub] = values
    pmu["resourceConflict"] = blocks
pmu.pop("peakBufferKiB", None)
pmu.pop("l2CacheHitRatePct", None)
l2_rate = l2_hit_rate(core_rows("L2Cache.csv"))
if l2_rate is not None:
    pmu["l2CacheHitRatePct"] = round(l2_rate, 2)
for direction in ("read", "write"):
    field = "gmReadGBs" if direction == "read" else "gmWriteGBs"
    pmu.pop(field, None)
    amounts = [number(row.get(f"{direction}_main_memory_datas(KB)")) for row in core_rows("Memory.csv")]
    if amounts and all(v is not None for v in amounts) and pmu.get("totalCycles", 0) > 0:
        pmu[field] = round(sum(amounts) * 1024 * clock_ghz / pmu["totalCycles"], 2)
        pmu["gmBandwidthSource"] = "derived_bytes_per_block_cycle"

pmu["socVersion"] = "Ascend910B3"
bundle.update(collectionMode="camodel_full", simTrace=trace, socVersion="Ascend910B3",
              shortLabel="_attn_fwd 910B3", label="_attn_fwd (910B3 · CAModel + 真机 PMU)",
              description="core 0 Cube 与两个 Vector 子核。周期以回放首条指令为零点。同步指令按通道和标志号配对。存活占用按指令操作数和张量范围推算，UB 同址别名按编译重放的最大张量范围估计。")
bundle["compilerDump"] = dict(irFileName="_attn_fwd.hivm.mlir", irTextLines=ir.splitlines()[2:],
                              pcToIrMap=[], memoryPlan=list(plan.values()))
# test_attn.py::run_one launches [1, 1, 128, 128] FP16 tensors. Both subkernels
# reference the same GM workspace, so take its extent once across the two IR bodies.
workspace_ends = [int(offset) + math.prod(map(int, shape.split("x"))) * int(bits) // 8
                  for offset, shape, bits in re.findall(
                      r'alloc_workspace\(\).*?offset = \[%c(\d+)\].*?to memref<([\dx]+)xf(\d+),', ir)]
workspace_bytes = max(workspace_ends)
tensor_elements = 128 * 128

def gm(name, size_bytes, stream, detail, address=None):
    allocation = dict(name=name, sizeKiB=size_bytes / 1024, stream=stream, detail=detail)
    if address is not None:
        allocation["baseAddress"] = address
    return allocation

# Block 0 starts at the first tile of each tensor. Match the two dot results and
# the vector-to-Cube intermediate by their actual DMA endpoints in this capture.
def addresses(core, pipe, size=None):
    return list(dict.fromkeys(r["gmAccess"]["address"] for r in trace
                              if r["coreId"] == core and r["pipe"] == pipe and "gmAccess" in r
                              and (size is None or r["gmAccess"]["bytes"] == size)))

q, p = addresses("AIC-0", "MTE2", 8192)
k, v = addresses("AIC-0", "MTE2", 32768)
qk, pv = addresses("AIC-0", "FixP")
vec_stores = addresses("AIV-0", "MTE3", 4096)
assert p in vec_stores and qk in addresses("AIV-0", "MTE2") and pv in addresses("AIV-0", "MTE2")
tile_f32 = 4 * 32 * 128 * 4
tile_f16 = tile_f32 // 2
assert p - qk == tile_f32 and pv - p == tile_f16 and workspace_bytes == 2 * tile_f32 + tile_f16
out = min(addr for addr in vec_stores if not p <= addr < pv)
m = min(addresses("AIV-0", "MTE3", 64))
workspace = gm("workspace", workspace_bytes, "Y_in", "编译工作区 · Cube 与 Vector 共享")
workspace["parts"] = [
    gm("QK", tile_f32, "Y_in", "FP32 · Q × Kᵀ，供 Vector 读取", qk),
    gm("P", tile_f16, "A", "FP16 · softmax 中间结果，作为 Cube 左操作数", p),
    gm("PV", tile_f32, "Y_in", "FP32 · P × V 累加结果，供 Vector 读取", pv),
]

bundle["compilerDump"]["gmAllocations"] = {
    "GM_A": dict(title="Q 输入", allocations=[
        gm("Q", tensor_elements * 2, "A", "FP16 · 1 × 1 × 128 × 128", q)]),
    "GM_B": dict(title="K / V 输入", allocations=[
        gm(name, tensor_elements * 2, "B", "FP16 · 1 × 1 × 128 × 128", addr) for name, addr in (("K", k), ("V", v))]),
    "GM_Y": dict(title="工作缓冲", allocations=[
        workspace,
        gm("acc", tensor_elements * 4, "Rsv", "FP32 · 启动时已分配，此分支未访问")]),
    "GM_Out": dict(title="输出", allocations=[
        gm("Out", tensor_elements * 2, "Out", "FP16 · 1 × 1 × 128 × 128", out),
        gm("M", 128 * 4, "Out", "FP32 · 128 个 log-sum-exp 值", m)]),
}
bundle["compilerDump"]["memorySource"] = dict(
    deviceProfile="OPPROF_20261207070822_JGIMXNWDDLESNKCI", simulatorProfile="OPPROF_20261207092451_XOJWANRKFFJCLXSL",
    profiledBinarySha256="8b3bd45ef29ab951d5bd7967f5d627cd52caf07e4a2bb5ba1a1bf78d0f308d31",
    compilerReplayBinarySha256="6af4cb5cb3a90a549946c6c2795c13a5e3581ad76e52fcb96fcaf83212717e09",
    simulatorSoc="Ascend910B3", originCycle=origin, blockId=0,
    notes="GM 张量大小来自 test_attn.py 的 run_one 和 _attention.forward，workspace 取共享工作区各分配末端的最大值。"
          "CAModel 与板端二进制相同。重编译的 HIVM 用于估计片上操作数所在分配区大小。")
lines_path = capture / "pc-lines.json"
if lines_path.exists():
    symbols = json.loads(lines_path.read_text(encoding="utf-8-sig"))
    dump = bundle["compilerDump"]
    source = symbols["source"]
    if (source["binarySha256"] != dump["memorySource"]["profiledBinarySha256"]
            or source["profile"] != dump["memorySource"]["simulatorProfile"]):
        raise ValueError("Line table belongs to a different capture")
    bindings = {}
    for rec in trace:
        core, pc = rec["coreId"], rec["pc"].lower()
        line = symbols["locations"].get(core, {}).get(pc)
        if line is not None:
            bindings[core, pc] = dict(coreId=core, pc=pc, irLine=line, pipe=rec["pipe"],
                                      opSymbol=rec["mnemonic"], opText=symbols["irTextLines"][line - 1].strip())
    dump.update(irFileName=symbols["irFileName"], irTextLines=symbols["irTextLines"],
                pcToIrMap=list(bindings.values()), lineTableSource=source)
    triton_path = capture / "triton-source.json"
    triton = (json.loads(triton_path.read_text(encoding="utf-8-sig")) if triton_path.exists() else previous_triton)
    if triton:
        if any(triton[key] != source[key] for key in ("irSha256", "binarySha256")):
            raise ValueError("Triton source map belongs to a different capture")
        dump["tritonSource"] = triton

def read_instruction_table(path):
    header = struct.Struct("<QBBBB")
    with path.open("rb") as src:
        while raw := src.read(header.size):
            size, kind, padding, version, reserved = header.unpack(raw)
            if reserved != 0x5a or padding > size or size > path.stat().st_size - src.tell():
                raise ValueError("Invalid visualize_data.bin section")
            if kind == 4:
                return json.loads(src.read(size - padding))
            src.seek(size, 1)
    raise ValueError("No instruction table in visualize_data.bin")


bundle.pop("instructionProfile", None)
if args.instruction_profile:
    profile = args.instruction_profile
    sha = hashlib.sha256((profile / "dump/aicore_binary.o").read_bytes()).hexdigest()
    if sha != bundle["compilerDump"]["memorySource"]["profiledBinarySha256"]:
        raise ValueError("Simulator instruction profile belongs to a different kernel binary")
    table = read_instruction_table(profile / "simulator/visualize_data.bin")
    fields = ("CcuCycles", "ICacheCycles", "ScalarCycles")
    cols = table["Instructions Dtype"]["Instructions"]
    if not any(cols.get(field) == 1 for field in fields):
        raise ValueError("Simulator instruction profile contains no overhead counters")
    # The trace starts at the kernel entry on AIC-0. A replay can load the same binary at a different base.
    replay_base = int((profile / "dump/pc_start_addr.txt").read_text().strip(), 0)
    trace_base = int(next(rec["pc"] for rec in trace if rec["coreId"] == "AIC-0"), 16)
    opcodes = {(rec["coreId"], rec["pc"].lower()): rec["mnemonic"] for rec in trace}
    by_core = {}
    for alias, core in (("cubecore0", "AIC-0"), ("veccore0", "AIV-0"), ("veccore1", "AIV-1")):
        core_name = f"core0.{alias}"
        if core_name not in table["Cores"]:
            continue
        index = table["Cores"].index(core_name)
        samples = {}
        for row in table["Instructions"]:
            pc = hex(int(row["Address"], 16) - replay_base + trace_base)
            count = row["Instructions Executed"][index]
            if count <= 0 or (core, pc) not in opcodes:
                continue
            if row["Source"].split()[0] != opcodes[core, pc]:
                raise ValueError(f"Simulator instruction mismatch at {core} {pc}")
            counters = {k: row[k][index] for k in fields if cols.get(k) == 1 and
                        k in row and isinstance(row[k][index], int) and row[k][index] >= 0}
            if counters:
                samples[pc] = dict(executions=count, **counters)
        by_core[core] = samples
    if not any(by_core.values()):
        raise ValueError("No simulator instruction addresses match the trace")
    bundle["instructionProfile"] = dict(profile=profile.name, binarySha256=sha, blockId=0, byCore=by_core)

target.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
