"""Match a single cube block's MTE2 intervals against its same-launch address log."""
from collections import defaultdict
import csv
import re

from tilelang_address_probe import entry
from tilelang_pto_pc import OPCODES


def possible_visits(intervals, schedule):
    """Keep every embedding, allowing lost instructions and either order of overlaps.

    A state is the set of recorded intervals already assigned to different visits.
    The input intervals are in start-cycle order. Of those remaining, any
    starting after the earliest end must wait.
    Walking the viable states backwards excludes matches with no complete suffix.
    """
    n = len(intervals)
    if not n or n > len(schedule) or len(schedule) > 4096 or n > 512:
        return None
    full = (1 << n) - 1
    allowed = [sum(1 << j for j, (_, _, line, offsets) in enumerate(intervals)
                   if line == site and (offsets is None or addr in offsets))
               for site, _, addr in schedule]
    frontiers = {}

    def frontier(mask):
        if mask not in frontiers:
            remaining = full ^ mask
            first_end = float("inf")
            bits = 0
            while remaining:
                bit = remaining & -remaining
                start, end, _, _ = intervals[bit.bit_length() - 1]
                if start > first_end:
                    break
                first_end = min(first_end, end)
                bits |= bit
                remaining ^= bit
            frontiers[mask] = bits
        return frontiers[mask]

    layers = [{0}]
    visited = 1
    for p, matching in enumerate(allowed):
        following = set()
        for mask in layers[-1]:
            if n - mask.bit_count() < len(schedule) - p:
                following.add(mask)  # This visit could be absent from the trace.
            bits = frontier(mask) & matching
            while bits:
                bit = bits & -bits
                following.add(mask | bit)
                bits ^= bit
            if visited + len(following) > 250_000:
                return None
        visited += len(following)
        if not following:
            return None
        layers.append(following)
    if full not in layers[-1]:
        return None
    viable = {full}
    result = [set() for _ in intervals]
    for p in reversed(range(len(schedule))):
        previous = layers[p] & viable
        for mask in layers[p]:
            bits = frontier(mask) & allowed[p]
            while bits:
                bit = bits & -bits
                if mask | bit in viable:
                    previous.add(mask)
                    result[bit.bit_length() - 1].add(p)
                bits ^= bit
        viable = previous
    return result


def uniform_readback(path, sites, blocks):
    tables = defaultdict(lambda: defaultdict(dict))
    invalid = set()
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            site = int(row["ir_line"])
            if site not in sites:
                continue
            op = sites[site]["operands"][0]
            block = int(row["block"])
            iteration, offset = int(row["loop_indices"]), int(row["offset_bytes"])
            values = tables[site][block]
            if (not 0 <= block < blocks or row["subblock"] != "0" or iteration in values or
                    (row["bank"], row["buffer"], row["direction"]) != ("L1", op["buffer"], "write") or
                    offset not in op["starts"]):
                invalid.add(site)
            values[iteration] = offset
    return {site: table[0] for site, table in tables.items() if site not in invalid
            and len(table) == blocks and all(v == table[0] for v in table.values())}


def loop_site(lines, head, site):
    # Only straight-line sites in a single static loop of the entry's cube section.
    # Sibling loops with the same SSA induction variable have different source lines.
    stack = []
    for line in range(head + 2, site + 1):
        stmt = lines[line - 1].strip()
        if stmt.startswith("}"):
            if not stack:
                return None
            stack.pop()
        if stmt.endswith("{"):
            stack.append((line, stmt))
    loops = [line for line, stmt in stack if stmt.startswith("scf.for ")]
    if (len(loops) == 1 and stack[0][1] == "pto.section.cube {" and
            all(stmt.startswith(("scf.for ", "scf.if ", "} else", "pto.section.cube "))
                for _, stmt in stack)):
        return loops[0]
    return None


def adjacent_flag(lines, site, step):
    kind = "wait_flag" if step < 0 else "set_flag"
    for line in range(site + step, 0 if step < 0 else len(lines) + 1, step):
        stmt = lines[line - 1].strip()
        if re.match(rf"pto\.{kind}(?:_dyn)?\[", stmt):
            return line
        # Crossing a region, call, transfer, or other effect loses the shared guard.
        if not re.match(r"%[\w.$-]+ = (?:builtin\.unrealized_conversion_cast|pto\.(?:constant|"
                        r"addptr|castptr|index_cast|addi|subi|muli|divi|remi|exti|trunci))\b", stmt):
            break
    return None


def transfer_mode(stmt):
    mode = re.match(r"\s*pto\.mte_gm_l1_frac [^,]+, [^,]+, (dn2nz|nd2nz),", stmt)
    return OPCODES["mte_gm_l1_frac"] + mode[1].upper() if mode else None


def loop_schedule(lines, sites, members, tables):
    flags, tags = set(), {}
    visits = []
    for site in members:
        plan = sites[site]
        tags.update({int(line): (site, set(values)) for line, values in plan["tagged"].items()})
        before, after = (adjacent_flag(lines, site, step) for step in (-1, 1))
        _, lo, step, length = plan["loops"][0]
        if any(i not in range(lo, lo + step * length, step) for i in tables[site]):
            return None
        for line in (before, after):
            if line:
                flags.add(line)
        for i, address in tables[site].items():
            visits.extend((line, i, address if line == site else None)
                          for line in (before, site, after) if line)
    return sorted(visits, key=lambda v: (v[1], v[0])), flags, tags


def matching_intervals(lane, original, dump, bindings, members, modes, flags, tags, sites):
    events, intervals, operands = [], [], []
    for ev in lane:
        native = bindings.get(ev["pc"])
        site = original.get(native)
        offsets = op = None
        if native in tags:
            site, offsets = tags[native]
        elif site in flags:
            pass
        elif native is None and len(modes.get(ev["mnemonic"], [])) == 1:
            site, = modes[ev["mnemonic"]]
            spans = dump.get("operandAddressesByPc", {}).get("AIC-0", {}).get(ev["pc"], [])
            if site not in members or len(spans) != 1:
                continue
            op = spans[0]
            expected = sites[site]["operands"][0]
            if any(op.get(k) != expected.get(k) for k in ("buffer", "mem", "direction",
                    "baseBytes", "sizeBytes", "accessBytes", "burstCount", "strideBytes", "starts")):
                continue
            offsets = set(op["starts"])
        else:
            continue
        events.append(ev)
        intervals.append((ev["startCycle"], ev["endCycle"], site, offsets))
        operands.append(op)
    return events, intervals, operands


def infer_l1_slots(source, profile, plans, original, csv_path, blocks, cube_cores):
    """Return per-original-site counts separately from direct tagged-PC matches."""
    if not cube_cores or not 0 < blocks <= cube_cores:
        return {}  # A physical lane could otherwise contain several block invocations.
    lines = source["compilerDump"]["irTextLines"]
    head, _ = entry(lines, source["kernelName"])
    sites = {p["operands"][0]["line"]: p for p in plans if p["kind"] == "mte_gm_l1_frac"
             and len(p["operands"]) == 1 and len(p["loops"]) == 1 and p["lanes"] == 1
             and p["operands"][0]["core"] == "AIC-0" and p["operands"][0]["mem"] == "L1"
             and p["operands"][0]["direction"] == "write" and p["operands"][0].get("starts")}
    if not sites:
        return {}
    tables = uniform_readback(csv_path, sites, blocks)
    modes = defaultdict(list)
    for line, stmt in enumerate(lines, 1):
        if stmt.lstrip().startswith("pto.mte_gm_l1_frac "):
            mode = transfer_mode(stmt)
            if not mode:
                return {}  # This site could share an otherwise apparently unique opcode.
            modes[mode].append(line)
    dump = profile["compilerDump"]
    bindings = {b["pc"]: b["irLine"] for b in dump["pcToIrMap"] if b["coreId"] == "AIC-0"}
    grouped = defaultdict(list)
    for site in tables:
        if loop := loop_site(lines, head, site):
            grouped[loop].append(site)
    lane = sorted((e for e in profile["simTrace"] if e["coreId"] == "AIC-0" and e.get("traceLane") == "MTE2"),
                  key=lambda e: e["startCycle"])
    totals = {}
    for members in grouped.values():
        compiled = loop_schedule(lines, sites, members, tables)
        if not compiled:
            continue
        schedule, flags, tags = compiled
        events, intervals, operands = matching_intervals(lane, original, dump, bindings, members, modes, flags, tags, sites)
        if not any(operands):
            continue
        matches = possible_visits(intervals, schedule)
        if matches is None:
            continue
        for ev, op, positions in zip(events, operands, matches):
            if not op:
                continue
            starts = sorted({schedule[p][2] for p in positions})
            if len(starts) >= len(op["starts"]):
                continue
            site = schedule[min(positions)][0]
            iterations = sorted({schedule[p][1] for p in positions})
            ev["operandAddresses"] = [dict(op, starts=starts, addressEvidence="inferred")]
            ev["memoryInference"] = (f"槽位推算 · 同次启动 {blocks} 个 block 的地址读回一致。"
                f"按同核 MTE2 区间和编译顺序匹配，可能的循环下标为 {', '.join(map(str, iterations))}。")
            counts = totals.setdefault(site, dict(inferredIntervals=0, narrowedIntervals=0))
            if len(starts) == 1:
                counts["inferredIntervals"] += 1
                name = "L1/" + op["buffer"]
                ids = [r["bufId"] for r in dump["memoryPlan"] if r["mem"] == "L1"
                       and (r["bufId"] == name or r["bufId"].startswith(name + "["))
                       and r["offsetKiB"] * 1024 == starts[0] and r["sizeKiB"] * 1024 == op.get("accessBytes")]
                if len(ids) == 1 and op.get("burstCount", 1) == 1:
                    ev["memoryOperands"] = dict(reads=[], writes=ids)
            else:
                counts["narrowedIntervals"] += 1
    return totals
