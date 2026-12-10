"""Instrument native PTO DMA sites using byte offsets from the original build."""
import itertools
import math
import re

SSA = r"%[\w.$-]+"
PTR = r"!pto\.ptr<([^,>]+),\s*(\w+)>"


def entry(lines, kernel):
    pattern = rf"^\s*func\.func @{re.escape(kernel)}\((.*)\).*?\bpto\.entry\b"
    matches = [(i, m[1]) for i, line in enumerate(lines) if (m := re.search(pattern, line))]
    if len(matches) != 1:
        raise ValueError("Expected one native PTO entry with a single-line device signature")
    i, args = matches[0]
    types = re.findall(rf"{SSA}\s*:\s*(!pto\.ptr<[^>]+>|[a-z]+\d+|index)", args)
    if len(types) != args.count("%"):
        raise ValueError("Unsupported device argument in PTO entry")
    return i, types


def site_list(profile):
    dump = profile["compilerDump"]
    result = []
    for core, sites in dump.get("operandAddresses", {}).items():
        for key, operands in sites.items():
            line = int(key)
            if not dump["irTextLines"][line - 1].lstrip().startswith("pto.mte_"):
                continue
            for op in operands:
                if len(op.get("starts", [])) > 1 and not op.get("scopeFootprint"):
                    result.append(dict(core=core, line=line, **op))
    return result


def context(lines, entry_line, index):
    """Maintain lexical scopes: numeric SSA names may be reused in sibling regions."""
    scopes = [{}]
    loops = [None]
    op_sections = [None]
    for i in range(entry_line + 1, index):
        s = lines[i].strip()
        if s.startswith("}"):
            if len(scopes) == 1:
                raise ValueError("Transfer is outside the selected entry")
            scopes.pop()
            loops.pop()
            op_sections.pop()
        m = re.match(rf"({SSA}) = (.*)", s)
        if m:
            scopes[-1][m[1]] = m[2]
        if s.endswith("{"):
            loop = None
            if "scf.for " in s:
                match = re.search(rf"scf\.for ({SSA}) = ({SSA}) to ({SSA}) step ({SSA})", s)
                defs = {k: v for scope in scopes for k, v in scope.items()}
                values = [re.fullmatch(r"pto.constant (-?\d+) : index", defs.get(v, ""))
                          for v in match.groups()[1:]] if match else []
                if not values or not all(values):
                    loop = False
                else:
                    lo, hi, step = [int(v[1]) for v in values]
                    loop = (match[1], lo, step, len(range(lo, hi, step))) if step > 0 else False
            elif not (s.startswith(("pto.section.", "scf.if ", "} else")) or
                      re.search(r"= scf.if ", s)):
                loop = False
            scopes.append({})
            loops.append(loop)
            op_sections.append(s if s.startswith("pto.section.") else None)
    if False in loops:
        raise ValueError("Probe needs statically bounded enclosing scf.for loops")
    section = next((s for s in reversed(op_sections) if s), "")
    return ({k: v for scope in scopes for k, v in scope.items()},
            [loop for loop in loops if loop], section)


def instrument_site(profile, lines, operands, base):
    site = operands[0]
    kernel = profile["kernelName"]
    head, _ = entry(lines, kernel)
    index = site["line"] - 1
    defs, loops, section = context(lines, head, index)
    if "%apv_" in "\n".join(lines):
        raise ValueError("Probe SSA prefix collides with input")
    op = lines[index].strip()
    # Native DMA signatures put source and destination in that order.
    match = re.match(rf"(pto\.mte_\w+) ({SSA}), ({SSA})[, ]", op)
    if not match:
        raise ValueError("Expected native single-line DMA with two pointer operands")
    pointers = []
    for operand in operands:
        ordinal = 1 if operand["direction"] == "read" else 2
        pointer = match[ordinal + 1]
        cast = re.fullmatch(rf"pto\.castptr ({SSA}) : i64 -> ({PTR})", defs.get(pointer, ""))
        bank = "ub" if operand["mem"].startswith("UB") else operand["mem"].lower()
        if not cast or cast[4] != bank:
            raise ValueError("Cannot verify the byte offset feeding the selected local pointer")
        pointers.append((ordinal, cast[1], cast[2]))
    vector = section.startswith("pto.section.vector")
    if not vector and not section.startswith("pto.section.cube"):
        raise ValueError("Expected a cube or vector section")
    lanes = 2 if vector else 1
    shape = [n for _, _, _, n in loops]
    length = math.prod(shape)
    if length < 1:
        raise ValueError("Empty loop at probe site")
    new = []
    indent = " " * (len(lines[index]) - len(lines[index].lstrip()))
    def emit(s, depth=0):
        new.append(indent + "  " * depth + s)

    emit("%apv_block = pto.get_block_idx")
    flat = "%apv_block"
    if vector:
        emit("%apv_lane = pto.get_subblock_idx")
        emit("%apv_two = pto.constant 2 : i64")
        emit("%apv_pair = pto.muli %apv_block, %apv_two : i64")
        emit("%apv_core = pto.addi %apv_pair, %apv_lane : i64")
        flat = "%apv_core"
    for i, (iv, lo, step, count) in enumerate(loops):
        p = f"%apv_l{i}_"
        emit(f"{p}i = pto.index_cast {iv} signed : index -> i64")
        emit(f"{p}lo = pto.constant {lo} : i64")
        emit(f"{p}delta = pto.subi {p}i, {p}lo : i64")
        digit = p + "delta"
        if step != 1:
            emit(f"{p}step = pto.constant {step} : i64")
            emit(f"{p}digit = pto.divi {digit}, {p}step signed : i64")
            digit = p + "digit"
        emit(f"{p}count = pto.constant {count} : i64")
        emit(f"{p}base = pto.muli {flat}, {p}count : i64")
        emit(f"{p}pos = pto.addi {p}base, {digit} : i64")
        flat = p + "pos"
    emit(f"%apv_fields = pto.constant {len(operands)} : i64")
    emit(f"%apv_row = pto.muli {flat}, %apv_fields : i64")
    for j in range(len(operands)):
        emit(f"%apv_base{j} = pto.constant {base + j} : i64")
        emit(f"%apv_pos{j} = pto.addi %apv_row, %apv_base{j} : i64")
        emit(f"%apv_index{j} = pto.index_cast %apv_pos{j} signed : i64 -> index")

    starts = [sorted(set(o["starts"])) for o in operands]
    if math.prod(map(len, starts)) > 32 or any(type(v) is not int or v < 0 for ss in starts for v in ss):
        raise ValueError("Expected up to 32 combinations of candidate byte addresses")
    tagged = {}
    store = '"pto.store"(%apv_log, %apv_index{}, {}) : (!pto.ptr<i64, gm>, index, i64) -> ()'
    for i, values in enumerate(itertools.product(*starts)):
        test = None
        for j, value in enumerate(values):
            val = f"%apv_addr{i}_{j}"
            emit(f"{val} = pto.constant {value} : i64", i)
            cond = f"%apv_match{i}_{j}"
            emit(f"{cond} = pto.cmpi eq {pointers[j][1]}, {val} signed : i64", i)
            if test:
                emit(f"%apv_both{i}_{j} = pto.and {test}, {cond} : i1", i)
                cond = f"%apv_both{i}_{j}"
            test = cond
        emit(f"scf.if {test} {{", i)
        transfer = op
        # Replace from right to left so the source token offsets remain valid.
        for j in sorted(range(len(values)), key=lambda j: -pointers[j][0]):
            ordinal, _, typ = pointers[j]
            ptr = f"%apv_ptr{i}_{j}"
            emit(f"{ptr} = pto.castptr %apv_addr{i}_{j} : i64 -> {typ}", i + 1)
            emit(store.format(j, f"%apv_addr{i}_{j}"), i + 1)
            a, b = match.span(ordinal + 1)
            transfer = transfer[:a] + ptr + transfer[b:]
        emit(transfer, i + 1)
        tagged[len(new)] = list(values)
        emit("} else {", i)
    depth = len(tagged)
    for j, (_, offset, _) in enumerate(pointers):
        emit(store.format(j,offset), depth)
    emit(op, depth)
    fallback = len(new)
    for i in reversed(range(depth)):
        emit("}", i)
    prefix = f"%apv_s{index}_"
    new = [line.replace("%apv_", prefix).replace(prefix+"log,", "%apv_log,") for line in new]
    return new, dict(operands=operands, lanes=lanes, loops=loops, length=length, base=base,
                     tagged=tagged, fallback=fallback, kind=match[1][4:])


def make_program(profile, lines, selected, blocks):
    kernel = profile["kernelName"]
    head, types = entry(lines, kernel)
    grouped = {}
    for site in selected:
        # A split FixPipe destination has one native offset within each UB bank.
        key = site["direction"]
        group = grouped.setdefault(site["line"], {})
        if key in group:
            a = group[key]
            if any(a.get(f) != site.get(f) for f in
                   ("buffer", "starts", "baseBytes", "sizeBytes", "accessBytes", "burstCount", "strideBytes")):
                raise ValueError(f"Ambiguous native pointer at line {site['line']}")
            if site["mem"] not in a["banks"]:
                if not all(m in ("UB0", "UB1") for m in (a["mem"], site["mem"])):
                    raise ValueError(f"Conflicting local memory banks at line {site['line']}")
                a["banks"].append(site["mem"])
        else:
            group[key] = dict(site, banks=[site["mem"]])
    if not grouped:
        raise ValueError("No matching dynamic DMA operands")
    output, plans, original = [], [], {}
    records = 0
    for n, line in enumerate(lines, 1):
        if n == head + 1:
            line = line.replace(") attributes", ", %apv_log: !pto.ptr<i64, gm>) attributes", 1)
            if "%apv_log:" not in line:
                raise ValueError("Unsupported PTO entry attribute syntax")
        if n not in grouped:
            output.append(line)
            original[len(output)] = n
            continue
        extra, plan = instrument_site(profile, lines, list(grouped[n].values()), records)
        at = len(output)
        plan["tagged"] = {at + k:v for k,v in plan["tagged"].items()}
        plan["fallback"] += at
        original.update({k:n for k in [*plan["tagged"], plan["fallback"]]})
        records += blocks * plan["lanes"] * plan["length"] * len(plan["operands"])
        output.extend(extra)
        plans.append(plan)
    return output, plans, original, types, records
