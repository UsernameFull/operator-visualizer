"""Convert one CANN simulator capture, board capture, or an explicitly paired set."""
import argparse
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

from capture_pmu import TABLES, number, read_pmu, rows
from capture_memory import enrich_memory
from capture_trace import read_trace, trace_file_match
from capture_vector import attach_vector_widths


def discover(root):
    traces, boards = {}, set()
    for directory, _, files in os.walk(root):
        directory = Path(directory)
        for name in files:
            path = directory / name
            match = trace_file_match(path)
            if match:
                group = directory.parent if name == "trace.json" else directory
                key = (group, int(match[1]))
                traces.setdefault(key, {}).setdefault(match[3], []).append(directory / name)
            elif name in TABLES:
                boards.add(directory)
    return traces, boards


def choose(options, label):
    if len(options) > 1:
        raise ValueError(f"Multiple {label} candidates; select one using --list and a directory/core option:\n"
                         + "\n".join(str(o) for o in options))
    return next(iter(options), None)


def metadata_value(values, override, flag):
    values = {v for v in values if v is not None and v != ""}
    if override is not None:
        values.add(override)
    if len(values) != 1:
        raise ValueError(f"{flag}: {'conflicting values ' + str(values) if values else 'missing metadata; supply this option'}")
    return values.pop()


def capture_log(directory, root, name):
    if directory is None:
        return ""
    for parent in (directory, *directory.parents):
        path = parent / name
        if path.is_file():
            return path.read_text(encoding="utf-8-sig", errors="replace")
        if parent == root:
            break
    return ""


def inferred_frequency(directory):
    """Cycle/time pairs are rounded by msprof. Return MHz precision only on agreement."""
    if directory:
        rates = set()
        for table in TABLES:
            for row in rows(directory / table):
                for sub in ("aic", "aiv"):
                    us = number(row.get(f"{sub}_time(us)"))
                    cycles = number(row.get(f"{sub}_total_cycles"))
                    if us and cycles:
                        rates.add(round(cycles / us))
        if len(rates) == 1:
            return rates.pop() / 1000
    return None


def compiler_info(directory, trace):
    if directory is None:
        return None, None
    dump_path = directory / "compilerDump.json"
    if dump_path.is_file():
        dump = json.loads(dump_path.read_text(encoding="utf-8-sig"))
        if not isinstance(dump, dict):
            raise ValueError(f"{dump_path}: expected compiler dump object")
        for key in ("memoryPlan", "pcToIrMap", "irTextLines"):
            if not isinstance(dump.setdefault(key, []), list):
                raise ValueError(f"{dump_path}: expected array {key}")
        return dump, None
    lines_path = directory / "pc-lines.json"
    if not lines_path.is_file():
        return None, None
    table = json.loads(lines_path.read_text(encoding="utf-8-sig"))
    lines = table["irTextLines"]
    bindings = {}
    for rec in trace:
        core, pc = rec["coreId"], rec["pc"]
        line = table["locations"].get(core, {}).get(pc)
        if line is not None:
            if not isinstance(line, int) or not 1 <= line <= len(lines):
                raise ValueError(f"Invalid source line {line} for {core} {pc}")
            bindings[core, pc] = dict(coreId=core, pc=pc, irLine=line, pipe=rec["pipe"],
                                      opSymbol=rec["mnemonic"], opText=lines[line - 1].strip())
    dump = dict(irFileName=table["irFileName"], irTextLines=lines, pcToIrMap=list(bindings.values()),
                memoryPlan=[], lineTableSource=table.get("source", {}))
    triton = directory / "triton-source.json"
    if triton.is_file():
        source = json.loads(triton.read_text(encoding="utf-8-sig"))
        if any(not source.get(k) or source[k] != dump["lineTableSource"].get(k) for k in ("binarySha256", "irSha256")):
            raise ValueError("Triton source and PC mappings belong to different builds")
        dump["tritonSource"] = source
    return dump, Path(table["irFileName"]).stem


def convert(args):
    root = args.capture.resolve()
    if not root.is_dir():
        raise ValueError(f"Not a capture directory: {root}")
    traces, boards = discover(root)
    if args.list:
        for (path, core), formats in sorted(traces.items()):
            print(f"trace  {path.relative_to(root)}  --core {core}  {', '.join(formats)}")
        for path in sorted(boards):
            names = [r.get("Op Name", "") for r in rows(path / "OpBasicInfo.csv")]
            print(f"pmu    {path.relative_to(root)}  {', '.join(names)}")
        return
    if not args.output:
        raise ValueError("Specify --output FILE")
    trace_dir = (root / args.trace_dir).resolve() if args.trace_dir else None
    board_dir = (root / args.pmu_dir).resolve() if args.pmu_dir else None
    candidates = [k for k in sorted(traces) if (trace_dir is None or trace_dir == k[0])
                  and (args.core is None or args.core == k[1])]
    # Our collector records one selected invocation per side. The sibling dump
    # is another representation of that simulator run, not a second launch.
    collected = (root / "commands.json").is_file()
    native = [k for k in candidates if "json" in traces[k] and k[0].name == "simulator"
              and k[0].parent.parent == root / "sim"]
    if collected and trace_dir is None and len(native) == 1 and all(
            k == native[0] or (k[0] == native[0][0].parent / "dump" and k[1] == native[0][1])
            for k in candidates):
        candidates = native
    selected = choose(candidates, "trace") if args.only != "pmu" else None
    board = choose([p for p in sorted(boards) if board_dir in (None, p)], "PMU") if args.only != "trace" else None
    if (trace_dir or args.core is not None or args.only == "trace") and not selected:
        raise ValueError("Requested trace was not found")
    if (board_dir or args.only == "pmu" or args.block is not None) and not board:
        raise ValueError("Requested PMU capture was not found")
    if not selected and not board:
        raise ValueError("No supported capture files")
    trace_dir = selected[0] if selected else None
    if selected and board and trace_dir != board and not (args.trace_dir and args.pmu_dir):
        native_pair = collected and selected in native and (root / "device") in board.parents
        if not native_pair and not (trace_dir == root / "sim" and board == root / "device"):
            raise ValueError("Select the corresponding --trace-dir and --pmu-dir, or --only trace/pmu")
    basic = rows(board / "OpBasicInfo.csv") if board else []
    if len(basic) > 1:
        raise ValueError("OpBasicInfo contains multiple invocations; select a single capture")
    info = next(iter(basic), {})
    simlog = capture_log(trace_dir, root, "sim.log")
    devlog = capture_log(board, root, "device.log")
    names = re.findall(r"Start profiling on (?:device \d+, )?kernel:\s*(\S+)", simlog + "\n" + devlog)
    socs = re.findall(r"use simulator (\S+) by --soc-version", simlog)
    freq_mhz = number(info.get("Current Freq"))
    rate = freq_mhz / 1000 if freq_mhz else args.freq_ghz or inferred_frequency(board)
    freq = metadata_value([rate], args.freq_ghz, "--freq-ghz")
    if not math.isfinite(freq) or freq <= 0:
        raise ValueError("Clock frequency must be positive and finite")
    paths = []
    if selected:
        formats = traces[selected]
        # Never use a dump to fill a missing JSON lane: the two exports may use different epochs.
        paths = sorted(formats.get("json") or formats["instr_log.dump"])
        lanes = [trace_file_match(p)[2] for p in paths]
        if len(lanes) != len(set(lanes)):
            raise ValueError(f"Duplicate trace exports for the same subcore in {trace_dir}")
    memory_records = []
    trace, origin, skipped = read_trace(paths, freq, memory_records)
    compiler, ir_kernel = compiler_info(trace_dir, trace)
    if compiler:
        socs += re.findall(r'hacc\.target<"([^"]+)">', "\n".join(compiler["irTextLines"][:5]))
    kernel = metadata_value([info.get("Op Name"), *names] if (info.get("Op Name") or names or args.kernel)
                            else [ir_kernel], args.kernel, "--kernel")
    soc = metadata_value([info.get("Soc Version"), *socs], args.soc, "--soc")
    source_map = args.source_map or (trace_dir / "source-map.json" if trace_dir else None)
    if args.source_map or (source_map and source_map.is_file()):
        if not selected:
            raise ValueError("A source map requires an instruction trace")
        from capture_source import load_source_map
        mapped = load_source_map(source_map, trace_dir, trace, kernel)
        # Keep compiler operand bindings when a verified source map supplies Python lines.
        if compiler and compiler.get("pcToIrMap"):
            if compiler["irTextLines"] != mapped["irTextLines"]:
                raise ValueError("Source map and compiler dump contain different IR")
            by_pc = {(b["coreId"], b["pc"].lower()): b for b in mapped["pcToIrMap"]}
            for binding in compiler["pcToIrMap"]:
                key = binding["coreId"], binding["pc"].lower()
                if key in by_pc and binding["irLine"] != by_pc[key]["irLine"]:
                    raise ValueError(f"Conflicting source and compiler IR line at {key}")
                by_pc[key] = binding
            mapped["pcToIrMap"] = list(by_pc.values())
        compiler = {**(compiler or {}), **{k: v for k, v in mapped.items() if k != "memoryPlan"},
                    "memoryPlan": (compiler or {}).get("memoryPlan", [])}
    compiler = enrich_memory(memory_records, soc, compiler)
    attach_vector_widths(paths, memory_records, soc)
    plan_path = trace_dir / "ub-plan.json" if trace_dir else None
    if plan_path and plan_path.is_file():
        from capture_source import _capture_pair, _sha
        plan = json.loads(plan_path.read_bytes())
        if plan["kernel"] != kernel or plan["profiledBinarySha256"] != _sha(_capture_pair(trace_dir)[0]):
            raise ValueError("UB plan belongs to another kernel or capture")
        if compiler is None:
            compiler = dict(irFileName="", irTextLines=[], pcToIrMap=[], memoryPlan=[])
        compiler["ubTensorPlan"] = plan
    mode = "camodel_full" if compiler else "camodel_trace_only" if selected else "onchip_pmu_static"
    bundle = dict(id="custom", label=f"{kernel} ({soc})", shortLabel=kernel, kernelName=kernel,
                  socVersion=soc, freqGHz=freq, collectionMode=mode, simTrace=trace,
                  description=f"CANN profiling: {kernel}",
                  captureSource=dict(traceFiles=[str(p.relative_to(root)) for p in paths],
                                     cycleOrigin=origin, simulatorCore=selected[1] if selected else None,
                                     frequencySource="OpBasicInfo" if freq_mhz else "argument" if args.freq_ghz else "cycles/time",
                                     pmuDir=str(board.relative_to(root)) if board else None, skippedLanes=skipped))
    if compiler:
        bundle["compilerDump"] = compiler
    if board:
        bundle["onChipPmu"] = read_pmu(board, args.block, soc, freq)
    out = args.output.resolve()
    if out.exists():
        raise ValueError(f"Output already exists: {out}; choose a new filename")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=out.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(bundle, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            f.close()
            os.link(tmp, out)
        finally:
            f.close()
            tmp.unlink(missing_ok=True)
    print(f"{out}: {kernel}; {len(trace)} instructions, origin={origin}; PMU={bool(board)}")
    if skipped:
        print(f"Unsupported lanes skipped: {skipped}", file=sys.stderr)
    if trace:
        dump = compiler or {}
        pc_lines = {(r["coreId"], r["pc"].lower()): r["irLine"] for r in dump.get("pcToIrMap", [])}
        source = dump.get("tritonSource", {})
        python_lines = {str(line) for f in [source, *source.get("relatedFiles", [])] for line in f.get("irToSource", {})}
        lines = [pc_lines.get((r["coreId"], r["pc"].lower())) for r in trace]
        print(f"Dynamic records: {sum(line is not None for line in lines)}/{len(trace)} mapped to IR, "
              f"{sum(str(line) in python_lines for line in lines)}/{len(trace)} mapped to Python; "
              f"{len(dump.get('memoryPlan', []))} local regions, "
              f"{sum(bool(r.get('memoryOperands')) for r in trace)} records with operands")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--list", action="store_true", help="List capture candidates without writing a bundle")
    parser.add_argument("--trace-dir", help="Trace directory relative to capture")
    parser.add_argument("--pmu-dir", help="Board CSV directory relative to capture")
    parser.add_argument("--only", choices=("trace", "pmu"))
    parser.add_argument("--core", type=int, help="Simulator core group")
    parser.add_argument("--block", type=int, help="Board block for scalar summaries and pipe metrics")
    parser.add_argument("--source-map", type=Path, help="Verified Triton source-map JSON (auto: source-map.json beside the trace set)")
    parser.add_argument("--kernel", help="Kernel name when absent from capture metadata")
    parser.add_argument("--soc", help="Device SoC when absent from capture metadata")
    parser.add_argument("--freq-ghz", type=float, help="Trace clock in GHz when absent from capture metadata")
    try:
        convert(parser.parse_args())
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.exit(2, f"import_capture: {error}\n")


if __name__ == "__main__":
    main()
