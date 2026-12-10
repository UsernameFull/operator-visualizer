"""Read one simulated core group, keeping all subcores on the same clock."""
import json
import math
import re
from collections import Counter


TRACE_FILE = re.compile(r"core(\d+)\.(cubecore0|veccore[01])\.(json|instr_log\.dump)$")


def trace_file_match(path):
    if path.name == "trace.json":
        return TRACE_FILE.fullmatch(path.parent.name + ".json")
    return TRACE_FILE.fullmatch(path.name)


CORES = {"cubecore0": "AIC-0", "veccore0": "AIV-0", "veccore1": "AIV-1"}
PIPES = {"CUBE": "Cube", "VEC": "Vector", "VECTOR": "Vector", "FIXP": "FixP",
         "FIXPIPE": "FixP", "MTE1": "MTE1", "MTE2": "MTE2", "MTE3": "MTE3",
         "SCALAR": "Scalar", "SCALARLDST": "Scalar", "FLOWCTRL": "Scalar", "FC": "Scalar"}
LINE = re.compile(r"\[info\]\s+\[(\d+)\]\s+\(PC:\s*(0x[\da-fA-F]+)\)\s+(\w+)\s*:"
                  r"\s*\(Binary:[^)]+\)\s+(\w+)(.*)")


def sync_fields(name, detail, core):
    compact = re.sub(r"\s+", "", detail)
    if name in ("SET_FLAG", "WAIT_FLAG"):
        flags = re.search(r"PIPE:(\w+),TRIGGERPIPE:(\w+),FLAGID:(\d+)", compact)
        if flags and flags[1] in PIPES and flags[2] in PIPES:
            src, dst = PIPES[flags[1]], PIPES[flags[2]]
            return (src if name == "SET_FLAG" else dst,
                    dict(kind=name.lower(), srcPipe=src, dstPipe=dst,
                         eventId=int(flags[3]), rawDetail=detail))
    peers = ["AIV-0", "AIV-1"] if core == "AIC-0" else ["AIC-0"]
    if name == "SET_CROSS_CORE":
        control = re.search(r"XT:X\d+=(0x[\da-fA-F]+|\d+)", compact)
        lane = re.search(r"\bPIPE:(\w+)", compact)
        if control and lane and lane[1] in PIPES and int(control[1], 0) & 255 == 0x21:
            return PIPES[lane[1]], dict(kind="sync_block_set", flagId=f"FLAG_{int(control[1], 0) >> 8}",
                                        peerCores=peers, rawDetail=detail)
    elif name in ("WAIT_FLAG_DEV", "WAIT_FLAG_DEVI"):
        flag = re.search(r"(?:XT:X\d+=|UIMM:)(0x[\da-fA-F]+|\d+)", compact)
        if flag:
            return "Scalar", dict(kind="sync_block_wait", flagId=f"FLAG_{int(flag[1], 0)}",
                                  peerCores=peers, rawDetail=detail)
    return None


def source_events(path, freq):
    if path.suffix == ".dump":
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                match = LINE.search(line)
                if match:
                    cycle, pc, lane, name, detail = match.groups()
                    yield int(cycle), int(cycle), lane, name, {"pc_addr": pc, "detail": detail}
                elif "(PC:" in line:
                    raise ValueError(f"Unrecognized instruction in {path}: {line[:120]}")
        return
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    events = data if isinstance(data, list) else data["traceEvents"]
    lanes = {e["pid"]: e["args"]["name"] for e in events if e.get("name") == "process_name"}
    for e in events:
        if e.get("ph") != "X" or not e.get("args", {}).get("pc_addr"):
            continue
        ts, dur = e["ts"], e["dur"]
        if not math.isfinite(ts) or not math.isfinite(dur) or dur < 0:
            raise ValueError(f"Invalid ts/dur in {path}")
        # Chrome trace X timestamps and durations are microseconds, regardless of displayTimeUnit.
        yield round(ts * freq * 1000), round((ts + dur) * freq * 1000), lanes.get(e["pid"], ""), e["name"], e["args"]


def read_trace(paths, freq, memory_records=None):
    records, skipped = [], Counter()
    for path in paths:
        core = CORES[trace_file_match(path)[2]]
        for start, end, lane, name, args in source_events(path, freq):
            sync = sync_fields(name, args.get("detail", ""), core)
            pipe = sync[0] if sync else PIPES.get(lane.upper())
            if lane == "ALL" and name == "BAR":
                pipe = "Scalar"  # Issue the all-pipe barrier on the control lane; keep its original scope.
            allowed = {"Scalar", "Cube", "FixP", "MTE1", "MTE2"} if core == "AIC-0" else {"Scalar", "Vector", "MTE2", "MTE3"}
            if pipe not in allowed:
                skipped[f"{core}/{lane}"] += 1
                continue
            rec = dict(coreId=core, pipe=pipe, mnemonic=name, pc=args["pc_addr"].lower(),
                       startCycle=start, endCycle=end, waitCycle=0, traceLane=lane)
            if path.suffix == ".dump":
                rec["timestampOnly"] = True
            for field in ("memoryOperands", "gmAccess", "localAccessHints", "localAddrOffsetBytes"):
                if field in args:
                    rec[field] = args[field]
            if sync:
                rec["syncOp"] = sync[1]
                if "RealStallCycles" in args:
                    rec["realStallCycles"] = int(args["RealStallCycles"])
            records.append(rec)
            if memory_records is not None and (pipe not in ("Scalar", "RF") or
                    (name == "MOV_SPR_XN" and "SPR:CTRL" in args.get("detail", ""))):
                memory_records.append((rec, args))
    if paths and not records:
        raise ValueError(f"No supported instructions in the selected trace: {dict(skipped)}")
    records.sort(key=lambda rec: rec["startCycle"])
    origin = records[0]["startCycle"] if records else None
    for i, rec in enumerate(records, 1):
        rec.update(seq=i, startCycle=rec["startCycle"] - origin, endCycle=rec["endCycle"] - origin)
    return records, origin, dict(skipped)
