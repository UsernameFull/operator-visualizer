"""Capture local DMA addresses from an Ascend PTO kernel on the device."""
import argparse
import array
from collections import Counter, defaultdict
import copy
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from capture_pmu import rows
from capture_source import _sha
from export_tilelang_source import attach_memory, fused_scope_text, gm_operand_name, native_evidence, vector_operands
from import_tilelang_device import read_timeline
from tilelang_address_probe import entry, make_program, site_list
from tilelang_probe_launch import launch_gm_allocations, normalize_launch
from tilelang_pto_pc import OPCODES, assemble, build_map
from tilelang_slot_alignment import infer_l1_slots

TOOLS = Path(__file__).resolve().parent


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def operand_coverage(profile):
    """Count each local operand of each interval once, using the same precedence as replay."""
    dump = profile["compilerDump"]
    bindings = {(b["coreId"], b["pc"]): str(b["irLine"]) for b in dump["pcToIrMap"]}
    by_opcode = defaultdict(Counter)
    for ev in profile["simTrace"]:
        if ev.get("syncOp") or ev["pipe"] not in ("MTE1", "MTE2", "MTE3", "FixP", "Cube", "Vector"):
            continue
        core, pc = ev["coreId"], ev["pc"]
        ops = ev.get("operandAddresses")
        if ops is None:
            ops = dump.get("operandAddressesByPc", {}).get(core, {}).get(pc)
        if ops is None:
            ops = dump.get("operandAddresses", {}).get(core, {}).get(bindings.get((core, pc)), [])
        counts = by_opcode[ev["mnemonic"]]
        counts["intervals"] += 1
        if not ops:
            counts["withoutLocalOperands"] += 1
        for op in ops:
            starts = op.get("starts", [])
            if op.get("scopeFootprint") or ev["mnemonic"] == "VF":
                key = "scopeOperands"
            elif len(starts) != 1:
                key = "candidateOperands" if starts else "allocationOnly"
            elif op.get("addressEvidence") == "probe":
                key = "measuredOperands"
            elif op.get("addressEvidence") == "inferred" or ev.get("memoryInference"):
                key = "inferredOperands"
            else:
                key = "staticOperands"
            counts[key] += 1
    return dict(by_opcode)


def vf_report_for_replay(report, source_lines, replay_lines):
    """Use the diagnostic IR's coordinates for both sampled and skipped VF instructions."""
    def scopes(lines):
        result = []
        for n, line in enumerate(lines):
            if line.strip() == "pto.vecscope {":
                end = lines.index(line[:line.index("pto.")] + "}", n + 1)
                result.append((n + 1, lines[n:end + 1]))
        return result

    src, dst = scopes(source_lines), scopes(replay_lines)
    # DMA instrumentation leaves VF bodies and their order intact, including repeated bodies.
    if [body for _, body in src] != [body for _, body in dst]:
        raise ValueError("VF scopes in the address replay differ from the sampled VF scopes")
    starts = {s: d for (s, _), (d, _) in zip(src, dst)}
    result = {k: v for k, v in report.items() if k not in ("baselineBinarySha256", "mlirSha256")}
    for field in ("sites", "skipped"):
        result[field] = [dict(site, scope=starts[site["scope"]],
                              line=site["line"] + starts[site["scope"]] - site["scope"])
                         for site in report[field]]
    return result


def viewer_package(source, diagnostic):
    result = dict(diagnostic)
    result.pop("vfSource", None)
    result["captureSource"] = {k: v for k, v in diagnostic["captureSource"].items() if k != "baselineBinarySha256"}
    if "vfAccessCapture" in source:
        lines = source.get("vfSource", source["compilerDump"])["irTextLines"]
        result["vfAccessCapture"] = vf_report_for_replay(source["vfAccessCapture"], lines,
                                                         diagnostic["compilerDump"]["irTextLines"])
    return result


def checked(cmd, root, log):
    with (root / log).open("w", encoding="utf-8") as out:
        print("Running", *map(str, cmd), flush=True)
        subprocess.run(cmd, cwd=root, stdout=out, stderr=subprocess.STDOUT, check=True)


def read_addresses(root, plans, records, blocks):
    raw = array.array("q")
    raw.frombytes((root / "readback.bin").read_bytes())
    if len(raw) != records or raw.itemsize != 8 or sys.byteorder != "little":
        raise ValueError("Unexpected device readback layout")
    observed = []
    with (root / "addresses.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["ir_line", "block", "subblock", "loop_indices", "bank", "buffer", "direction", "offset_bytes"])
        for plan in plans:
            operands = plan["operands"]
            seen = {}
            for block in range(blocks):
                for lane in range(plan["lanes"]):
                    for iteration in range(plan["length"]):
                        row = (block * plan["lanes"] + lane) * plan["length"] + iteration
                        at = plan["base"] + row * len(operands)
                        values = tuple(raw[at:at+len(operands)])
                        if all(v == -1 for v in values):
                            continue
                        coords = []
                        t = iteration
                        for _, lo, step, count in reversed(plan["loops"]):
                            t, x = divmod(t, count)
                            coords.append(lo + x * step)
                        for op, address in zip(operands, values):
                            extent = (op.get("burstCount", 1)-1)*op.get("strideBytes", 0) + op.get("accessBytes", 1)
                            if not op["baseBytes"] <= address <= op["baseBytes"] + op["sizeBytes"] - extent:
                                raise ValueError(f"Out-of-allocation readback at line {op['line']}: {address}")
                            bank = ("UB" + str(lane) if plan["lanes"] == 2 and op["mem"].startswith("UB")
                                    else "+".join(op["banks"]))
                            writer.writerow([op["line"], block, lane, "/".join(map(str,reversed(coords))),
                                             bank, op["buffer"], op["direction"], address])
                        seen.setdefault(lane, set()).add(values)
            observed.append(seen)
    return observed


def probe_operands(spans, plan, values, lane):
    for i, selected in enumerate(plan["operands"]):
        banks = (["UB" + str(lane)] if plan["lanes"] == 2 and selected["mem"].startswith("UB")
                 else selected["banks"])
        for bank in banks:
            op = next((op for op in spans if op["mem"] == bank and
                       op["direction"] == selected["direction"] and op["buffer"] == selected["buffer"]), None)
            if op is None:
                op = {k: v for k, v in selected.items() if k not in ("banks", "line", "core")}
                op["mem"] = bank
                spans.append(op)
            if values is None:
                op.pop("starts", None)
            else:
                op["starts"] = [values[i]]
                op["addressEvidence"] = "probe"


def vector_evidence(build, source):
    path = build / "tir-sites.json"
    if not path.exists():
        return {}
    tir = json.loads(path.read_text(encoding="utf-8"))
    manifest = json.loads((build / "manifest.json").read_text(encoding="utf-8"))
    meta = source["compilerDump"]["lineTableSource"]
    if (manifest.get(path.name) != _sha(path) or tir["mlirSha256"] != meta["mlirSha256"] or
            tir["binarySha256"] != meta["profiledBinarySha256"]):
        raise ValueError("VF footprints differ from the original compiler build")
    if manifest.get("build.log") != _sha(build / "build.log"):
        raise ValueError("Compiler allocation log differs from the recorded build")
    return native_evidence(source["compilerDump"]["irTextLines"], tir)


def shared_dma_operands(source, evidence, build, events, pc_map, base):
    """Compare all native sites for an opcode; a shared identity need not imply a unique PC/slot."""
    if not evidence:
        return {}
    old = source["compilerDump"]
    # Resolve original TIR geometry for every eligible row, even when that PC
    # was dropped from the original board trace. These are static sites only.
    rows, bindings = [], []
    for n, row in evidence.items():
        kind = row["kind"]
        if not kind.startswith("mte_"):
            continue
        opcode = OPCODES.get(kind)
        if not opcode:
            continue
        if kind == "mte_gm_l1_frac":
            text = old["irTextLines"][n-1]
            mode = next((m for m in ("nd2nz", "dn2nz") if ", " + m + "," in text), None)
            if not mode:
                return {}
            opcode += mode.upper()
        for core in (("AIV-0", "AIV-1") if kind in ("mte_ub_l1", "mte_ub_gm") else ("AIC-0",)):
            rows.append(dict(coreId=core, pc=hex(n), mnemonic=opcode))
            bindings.append(dict(coreId=core, pc=hex(n), irLine=n))
    compiler = dict(irTextLines=old["irTextLines"], pcToIrMap=bindings, memoryPlan=[])
    attach_memory(build, compiler, rows, evidence)
    choices = defaultdict(list)
    for row in rows:
        core, n = row["coreId"], int(row["pc"], 16)
        spans = compiler.get("operandAddresses", {}).get(core, {}).get(str(n), [])
        choices[core, row["mnemonic"]].append((spans, row.get("gmOperandName")))
    result = {}
    for ev in events:
        key = ev["coreId"], ev["pc"]
        if key in result:
            continue
        mnemonic = ev["mnemonic"]
        options = [item for (core, op), items in choices.items()
                   if core == key[0] and mnemonic.startswith(op) for item in items]
        dests = pc_map.get("fixUbOffsets", {}).get(hex(int(ev["pc"], 16) - base))
        if mnemonic.startswith("FIX_L0C_TO_UB") and dests:
            options = [(ops, gm) for ops, gm in options if any(op["direction"] == "write" and
                       any(op["baseBytes"] <= a < op["baseBytes"] + op["sizeBytes"] for a in dests) for op in ops)]
        if not options or not options[0][0]:
            continue
        first, gm = options[0]
        def signature(op):
            return {k: v for k, v in op.items() if k != "starts"}
        if any(other_gm != gm or list(map(signature, ops)) != list(map(signature, first)) for ops, other_gm in options):
            continue
        spans = copy.deepcopy(first)
        for i, item in enumerate(spans):
            starts = [ops[i].get("starts", []) for ops, _ in options]
            if all(starts):
                item["starts"] = sorted({v for values in starts for v in values})
            else:
                item.pop("starts", None)
        result[key] = spans, gm
    return result


def replay(source, lines, plans, original, pc_map, observed, trace, log, core, evidence=None, build=None):
    elf = trace / "dump/aicore_binary.o"
    if pc_map["binarySha256"] != _sha(elf):
        raise ValueError("Diagnostic InstrTimeline and PC map have different device ELFs")
    base = int((trace / "dump/pc_start_addr.txt").read_text().strip(), 0)
    info, = rows(trace / "OpBasicInfo.csv")
    if info["Op Name"] != source["kernelName"]:
        raise ValueError("Unexpected profiled kernel")
    freq = float(info["Current Freq"]) / 1000
    events, _, origin, skipped = read_timeline(trace / "trace.json", core, freq)
    old = source["compilerDump"]
    tags = {line: (p, tuple(values), observed[i]) for i, p in enumerate(plans) for line, values in p["tagged"].items()}
    tags.update({p["fallback"]: (p, None, observed[i]) for i, p in enumerate(plans)})
    old_bindings = {(b["coreId"], b["pc"]): b for b in old["pcToIrMap"]}
    gm_names, streams = defaultdict(set), defaultdict(set)
    for rec in source["simTrace"]:
        binding = old_bindings.get((rec["coreId"], rec["pc"]))
        if binding:
            key = rec["coreId"], binding["irLine"]
            gm_names[key, rec["mnemonic"]].add(rec.get("gmOperandName"))
            streams[key].add(binding.get("streamHint"))
    shared = shared_dma_operands(source, evidence, build, events, pc_map, base) if build else {}
    bindings, operands, by_pc, measured = {}, {}, {}, 0
    for ev in events:
        subcore = ev["coreId"]
        offsets = pc_map["offsets"]["aic" if subcore == "AIC-0" else "aiv"]
        pc = ev["pc"]
        relative = hex(int(pc, 16) - base)
        scopes = pc_map.get("fusedVectorScopes", {}).get(relative, []) if ev["mnemonic"] == "VF" else []
        new = scopes[0] if scopes else offsets.get(relative)
        if new not in original:
            agreed = shared.get((subcore, pc))
            if agreed:
                spans, gm = agreed
                by_pc.setdefault(subcore, {})[pc] = spans
                ev["memoryOperands"] = dict(reads=[], writes=[])
                if gm:
                    ev["gmOperandName"] = gm
            continue
        line = original[new]
        bindings[subcore, pc] = dict(coreId=subcore, pc=pc, irLine=new, pipe=ev["pipe"],
                                     opSymbol=ev["mnemonic"], opText=lines[new-1].strip())
        key = subcore, line
        row = (evidence or {}).get(line)
        previous = gm_names[key, ev["mnemonic"]]
        if row:
            name = gm_operand_name(row, ev["mnemonic"])
            if name:
                if previous - {name, None}:
                    raise ValueError(f"GM operand at line {line} differs from the original trace")
                ev["gmOperandName"] = name
        elif len(previous) == 1 and None not in previous:
            ev["gmOperandName"], = previous
        if len(streams[key]) == 1 and None not in streams[key]:
            bindings[subcore, pc]["streamHint"], = streams[key]
        spans = copy.deepcopy(old.get("operandAddresses", {}).get(subcore, {}).get(str(line), []))
        if ev["mnemonic"] == "VF" and (scopes or not spans):
            members = scopes or [new]
            if scopes:
                bindings[subcore, pc]["opText"] = fused_scope_text(scopes)
            spans = vector_operands(subcore, [original[n] for n in members], evidence, old["memoryPlan"]) if evidence else []
        if new in tags:
            plan, values, seen = tags[new]
            lane = int(subcore[-1]) if plan["lanes"] == 2 else 0
            possible = seen.get(lane, set())
            if values is None:
                known = {tuple(v) for v in plan["tagged"].values()}
                matches_readback = bool(possible - known)
            else:
                matches_readback = values in possible
            if not matches_readback:
                raise ValueError(f"Timed PC {pc} disagrees with the same run's address log")
            probe_operands(spans, plan, values, lane)
            measured += int(values is not None)
        if spans:
            operands.setdefault(subcore, {})[str(new)] = spans
            reads, writes = [], []
            for op in spans:
                if len(op.get("starts", [])) != 1 or not op.get("accessBytes") or op.get("burstCount", 1) != 1:
                    continue
                name = op["mem"] + "/" + op["buffer"]
                for region in old["memoryPlan"]:
                    if (region["bufId"] == name or region["bufId"].startswith(name + "[")) and (
                        region["offsetKiB"]*1024 == op["starts"][0] and region["sizeKiB"]*1024 == op["accessBytes"]):
                        (reads if op["direction"] == "read" else writes).append(region["bufId"])
            ev["memoryOperands"] = dict(reads=reads,writes=writes)
    dump = dict(codeKind="mlir",irFileName="probe.mlir",irTextLines=lines,pcToIrMap=list(bindings.values()),
                operandAddresses=operands,operandAddressesByPc=by_pc,memoryPlan=old["memoryPlan"],
                lineTableSource=dict(profiledBinarySha256=pc_map["binarySha256"], mlirSha256=pc_map["mlirSha256"],
                                     loadAddress=hex(base), method="Diagnostic ELF verified single-site PTO variants"),
                memorySource=dict(method="实机地址读回，按同一诊断 ELF 的分支 PC 定位轮转槽"))
    if old.get("kernelSource"):
        src = dump["kernelSource"] = copy.deepcopy(old["kernelSource"])
        for f in [src, *src.get("relatedFiles", [])]:
            for field in ("irToSource","irToCallsite"):
                if field in f:
                    mapping = f[field]
                    f[field] = {str(new):mapping[str(line)] for new,line in original.items() if str(line) in mapping}
    result = dict(id="custom",kernelName=source["kernelName"],label=source["kernelName"]+" · TileLang 地址实采",
                  shortLabel="地址实采",collectionMode="board_instr",socVersion=source["socVersion"],freqGHz=freq,
                  description="诊断内核运行的真机时间线，地址由分支 PC 和本次 GM 读回核对。",
                  captureSource=dict(boardCore=core,simulatorCore=None,traceFiles=["trace.json"],
                                     cycleOrigin=origin,pmuDir=None,skippedLanes=skipped,
                                     frequencySource="OpBasicInfo",dataLoss="data loss" in log.lower()),
                  simTrace=events,compilerDump=dump)
    return result, measured


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("profile",type=Path, help="Original verified single-stage TileLang viewer profile")
    cli.add_argument("--list",action="store_true",help="List probeable dynamic DMA and MAD operands without an NPU")
    cli.add_argument("--instr-timeline-pipe", help="Optional msprof pipe filter, for example mte1 or 'mte1|cube'")
    cli.add_argument("--launch-template",type=Path,help="Create a JSON template in native device argument order")
    cli.add_argument("--buffer",help="Optional tensor name")
    cli.add_argument("--direction",choices=["read","write"])
    cli.add_argument("--line",type=int,help="Optional native MLIR line")
    cli.add_argument("--pto-build",type=Path)
    cli.add_argument("--launch",type=Path,help="JSON with blocks and args in native PTO entry order")
    cli.add_argument("--output",type=Path,help="New evidence directory")
    cli.add_argument("--core",type=int,help="Physical core group of the original InstrTimeline (defaults to that capture)")
    cli.add_argument("--workers",type=int,default=4)
    args = cli.parse_args()
    source = json.loads(args.profile.read_text(encoding="utf-8-sig"))
    source.pop("addressReplay", None)  # Re-collect against the original, even from a combined package.
    if args.launch_template:
        _, types = entry(source["compilerDump"]["irTextLines"], source["kernelName"])
        fields = [dict(type=t, bytes=None) if t.startswith("!pto.ptr") else dict(type=t, value=None) for t in types]
        with args.launch_template.open("x", encoding="utf-8") as out:
            json.dump(dict(blocks=None, device=0, dynamicUbBytes=0, args=fields), out, indent=2)
        return
    selected = [op for op in site_list(source) if (not args.buffer or op["buffer"] == args.buffer)
                and (not args.direction or op["direction"] == args.direction) and (not args.line or op["line"] == args.line)]
    if args.list:
        for op in selected:
            print(op["core"],op["line"],op["mem"],op["buffer"],op["direction"],op.get("starts") or "readback only")
        return
    if not all((args.pto_build,args.launch,args.output)):
        cli.error("Collection requires --pto-build, --launch and --output")
    board_core = source["captureSource"]["boardCore"]
    if args.core is not None and args.core != board_core:
        cli.error(f"Original InstrTimeline is for core {board_core}; import that core's trace before changing --core")
    args.core = board_core
    if args.instr_timeline_pipe and not set(args.instr_timeline_pipe.split("|")) <= {"mte1","mte2","mte3","cube","vector","fixp"}:
        cli.error("Use pipe names separated by | (mte1,mte2,mte3,cube,vector,fixp)")
    evidence = source["compilerDump"]["lineTableSource"]
    src, elf = (args.pto_build / n for n in ("kernel.mlir","kernel.aibin"))
    if evidence["mlirSha256"] != _sha(src) or evidence["profiledBinarySha256"] != _sha(elf):
        raise ValueError("Original source profile, native MLIR and ELF must belong to the same build")
    lines = src.read_text(encoding="utf-8").splitlines()
    if lines != source["compilerDump"]["irTextLines"]:
        raise ValueError("Source profile line table differs from compiler input")
    layout = json.loads(args.launch.read_text(encoding="utf-8-sig"))
    blocks = layout["blocks"]
    _, types = entry(lines, source["kernelName"])
    normalize_launch(layout, types, args.launch.parent)
    skipped = []
    transformed, plans, original, types, count = make_program(source, lines, selected, blocks, skipped)
    for site in skipped:
        print(f"Skipped IR line {site['irLine']}: {site['reason']}", file=sys.stderr)
    if count > 2**27 or not count:
        raise ValueError("Invalid diagnostic buffer size (supported range: 1 to 2^27 int64 records)")
    root = args.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    save(root/"launch.json",dict(abi=layout,types=types,symbol=source["kernelName"],records=count))
    save(root/"sites.json",plans)
    shutil.copyfile(elf,root/"baseline.aibin")
    (root/"probe.mlir").write_text("\n".join(transformed)+"\n",encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        binary = assemble(transformed,Path(tmp))
        shutil.copyfile(binary,root/"probe.aibin")
    # Rebuild only transfer sites and other selected instruction kinds, matching within their actual function.
    pc_map = build_map(root/"probe.mlir",root/"probe.aibin",source["kernelName"],args.workers)
    save(root/"pc-map.json",pc_map)
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    checked(["g++","-shared","-fPIC","-O2",TOOLS/"tilelang_probe_launch.cpp","-I"+str(cann/"include"),
             "-L"+str(cann/"lib64"),"-lascendcl","-o",root/"launch.so"],root,"host-build.log")
    runner = [sys.executable,TOOLS/"tilelang_probe_launch.py",root]
    checked([*runner,"baseline"],root,"baseline.log")
    pipe_filter = ["--instr-timeline-pipe=" + args.instr_timeline_pipe] if args.instr_timeline_pipe else []
    checked(["msprof","op","--kernel-name="+source["kernelName"],"--aic-metrics=InstrTimeline",*pipe_filter,"--warm-up=0",
             "--launch-count=1","--output="+str(root/"board"),*runner,"probe"],root,"board.log")
    if (root/"baseline-outputs.json").read_bytes() != (root/"probe-outputs.json").read_bytes():
        raise ValueError("Marked outputs differ between the original and diagnostic launches")
    observed = read_addresses(root,plans,count,blocks)
    trace, = (root/"board").glob("OPPROF_*")
    native = vector_evidence(args.pto_build, source)
    profile, mapped = replay(source,transformed,plans,original,pc_map,observed,trace,
                             (root/"board.log").read_text(errors="replace"),args.core,
                             native,args.pto_build)
    profile["compilerDump"]["gmAllocations"] = launch_gm_allocations(source, layout, native)
    cube_cores = json.loads((root / "launch.json").read_text(encoding="utf-8")).get("cubeCores")
    board, = rows(trace / "OpBasicInfo.csv")
    inferred = {}
    if int(board["Block Dim"]) == blocks:
        inferred = infer_l1_slots(source, profile, plans, original, root / "addresses.csv", blocks, cube_cores)
    # Count captured dynamic intervals separately from block/iteration address readbacks.
    bound = {(b["coreId"], b["pc"]): b["irLine"] for b in profile["compilerDump"]["pcToIrMap"]}
    hits = Counter(bound.get((e["coreId"], e["pc"])) for e in profile["simTrace"])
    totals = []
    for plan, seen in zip(plans, observed):
        totals.append(dict(irLine=plan["operands"][0]["line"], kind=plan["kind"],
                           resolvedIntervals=sum(hits[n] for n in plan["tagged"]),
                           fallbackIntervals=hits[plan["fallback"]],
                           observedOffsets={str(lane): sorted(values) for lane, values in seen.items()},
                           **inferred.get(plan["operands"][0]["line"], {})))
    profile["captureSource"]["addressProbe"] = dict(sites=len(plans), resolvedIntervals=mapped,
        timelinePipes=args.instr_timeline_pipe or "all", outputsMatched=True)
    save(root/"coverage.json", dict(core=args.core, binarySha256=pc_map["binarySha256"],
         operandsByOpcode=operand_coverage(profile), skippedSites=skipped,
         dataLoss=profile["captureSource"]["dataLoss"], intervals=len(profile["simTrace"]),
         alignmentScope=dict(blocks=blocks, cubeCores=cube_cores),
         resolvedIntervals=mapped, sites=totals))
    save(root/"profile.json",profile)
    save(root/"viewer.json", viewer_package(source, profile))
    print(f"{len(plans)} probe sites, {len(profile['simTrace'])} captured intervals, {mapped} address-resolved intervals")


if __name__ == "__main__":
    main()
