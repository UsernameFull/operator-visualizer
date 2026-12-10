"""Package a TileLang board InstrTimeline, matching MemoryDetail and native PTO compiler capture."""
import argparse
import json
import math
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from capture_pmu import indexed_rows, number, read_pmu, rows
from capture_memory_wave import read_memory_wave
from capture_source import _sha, load_source_map
from capture_trace import PIPES, sync_fields
from export_tilelang_source import export, attach_memory, fused_scope_text, vector_operands
from tilelang_address_probe import entry
from tilelang_probe_launch import launch_gm_allocations, normalize_launch


def read_timeline(path, core, freq):
    lanes = {f"core{core}.cubecore": "AIC-0", f"core{core}.cubecore0": "AIC-0",
             f"core{core}.veccore0": "AIV-0", f"core{core}.veccore1": "AIV-1"}
    records, pcs, skipped = [], defaultdict(set), Counter()
    events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    for event in events:
        subcore = lanes.get(event.get("pid"))
        if not subcore or event.get("ph") != "X":
            continue
        lane = event["tid"]
        pipe = PIPES.get(str(lane).upper())
        raw_pc = event.get("args", {}).get("pc_addr")
        if not pipe or not raw_pc:
            skipped[f"{subcore}/{lane}"] += 1
            continue
        ts, dur = event["ts"], event["dur"]
        if not math.isfinite(ts) or not math.isfinite(dur) or dur < 0:
            raise ValueError("Invalid InstrTimeline interval")
        pc = int(raw_pc, 0)
        pcs[subcore].add(pc)
        rec = dict(coreId=subcore, pipe=pipe, traceLane=lane, pc=hex(pc),
                            mnemonic=event["name"], waitCycle=0, startCycle=round(ts * freq * 1000),
                            endCycle=round((ts + dur) * freq * 1000))
        flag = re.fullmatch(r"(SET|WAIT)_(FLAGI?|INTRA_BLOCK)(?:_V)?", rec["mnemonic"])
        if flag:
            detail = event["args"].get("detail", "")
            decoded = sync_fields(rec["mnemonic"], detail, subcore)
            action = flag[1].lower()
            rec["syncOp"] = decoded[1] if decoded else dict(
                kind=f"sync_block_{action}" if flag[2] == "INTRA_BLOCK" else f"{action}_flag",
                rawDetail=detail or rec["mnemonic"])
        records.append(rec)
    if not records:
        raise ValueError(f"No instruction intervals for core group {core}")
    records.sort(key=lambda r: r["startCycle"])
    origin = records[0]["startCycle"]
    for seq, rec in enumerate(records, 1):
        rec.update(seq=seq, startCycle=rec["startCycle"] - origin, endCycle=rec["endCycle"] - origin)
    return records, pcs, origin, skipped


def memory_rates(directory, block):
    rates = []
    for table in ("Memory", "MemoryL0", "MemoryUB"):
        for (index, core), row in indexed_rows(directory / (table + ".csv")).items():
            if index != block:
                continue
            for name, raw in row.items():
                if name and "_bw" in name and name.endswith("(GB/s)") and (value := number(raw)) is not None:
                    rates.append(dict(core=core, counter=name.removesuffix("(GB/s)"), gbps=value))
    return rates


def package(args):
    board, = rows(args.trace_dir / "OpBasicInfo.csv")
    kernel = board["Op Name"]
    freq = float(board["Current Freq"]) / 1000
    pmu_info, = rows(args.pmu_dir / "OpBasicInfo.csv")
    for key in ("Op Name", "Device Id", "Block Dim", "Mix Block Dim", "Current Freq"):
        if board.get(key) != pmu_info.get(key):
            raise ValueError(f"Timeline and PMU metadata differ: {key}")
    def binary(root):
        return root / "dump" / "aicore_binary.o"
    if _sha(binary(args.trace_dir)) != _sha(binary(args.pmu_dir)):
        raise ValueError("Timeline and PMU are from different device binaries")
    records, pcs, origin, skipped = read_timeline(args.trace_dir / "trace.json", args.core, freq)
    args.kernel = kernel
    table, operands = export(args, pcs)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "source-map.json"
        path.write_text(json.dumps(table), encoding="utf-8")
        compiler = load_source_map(path, args.trace_dir, records, kernel)
    attach_memory(args.pto_build, compiler, records, operands)
    if getattr(args, "launch", None):
        layout = json.loads(args.launch.read_text(encoding="utf-8-sig"))
        _, types = entry(compiler["irTextLines"], kernel)
        normalize_launch(layout, types, args.launch.parent)
        if layout["blocks"] != int(board["Block Dim"]):
            raise ValueError("Launch block count differs from InstrTimeline")
        compiler["gmAllocations"] = launch_gm_allocations(dict(kernelName=kernel, compilerDump=compiler), layout, operands)
    for binding in compiler["pcToIrMap"]:
        scope_lines = table.get("fusedVectorScopes", {}).get(binding["coreId"], {}).get(binding["pc"])
        if not scope_lines:
            continue
        core = binding["coreId"]
        binding["opText"] = fused_scope_text(scope_lines)
        spans = vector_operands(core, scope_lines, operands, compiler["memoryPlan"])
        compiler["operandAddresses"][core][str(binding["irLine"])] = spans
        for rec in records:
            if (rec["coreId"], rec["pc"]) == (core, binding["pc"]):
                # Exact local ranges are derived by the viewer, including partial writes.
                rec.pop("localAccessHints", None)
                rec["memoryOperands"] = dict(reads=[], writes=[])
    pmu = read_pmu(args.pmu_dir, args.block, args.soc, freq, invalid={})
    pmu["memoryBandwidth"] = memory_rates(args.pmu_dir, args.block)
    wave = {}
    if args.memory_wave or args.wave_elf:
        if not (args.memory_wave and args.wave_elf):
            raise ValueError("Provide both the memory VCD and its simulator ELF")
        if args.memory_wave.name != f"core{args.core}_wave.vcd" or _sha(args.wave_elf) != _sha(binary(args.trace_dir)):
            raise ValueError("Memory VCD core or simulator ELF differs from the selected workload")
        wave["memoryWave"] = read_memory_wave(args.memory_wave)
    return dict(id="custom", label=args.label or f"TileLang · {kernel}", shortLabel=kernel,
                collectionMode="board_instr", kernelName=kernel, socVersion=args.soc, freqGHz=freq,
                description="真机 InstrTimeline 记录的指令区间，MemoryDetail 独立采集。",
                simTrace=records, compilerDump=compiler, onChipPmu=pmu, **wave,
                captureSource=dict(traceFiles=[str(args.trace_dir / "trace.json")], cycleOrigin=origin,
                                   simulatorCore=None, boardCore=args.core, pmuDir=str(args.pmu_dir),
                                   frequencySource="OpBasicInfo", skippedLanes=skipped,
                                   dataLoss=args.data_loss))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("trace-dir", "pmu-dir", "pto-build", "pc-map", "output"):
        cli.add_argument("--" + option, type=Path, required=True)
    cli.add_argument("--soc", required=True)
    cli.add_argument("--block", type=int, default=0)
    cli.add_argument("--core", type=int, default=0)
    cli.add_argument("--label")
    cli.add_argument("--launch", type=Path, help="Native arguments.json from this profiled launch (GM allocation sizes)")
    cli.add_argument("--memory-wave", type=Path)
    cli.add_argument("--wave-elf", type=Path)
    cli.add_argument("--data-loss", action="store_true", help="Profiler reported dropped instructions")
    args = cli.parse_args()
    result = package(args)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
