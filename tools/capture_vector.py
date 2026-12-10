"""Recover contiguous A3 UB operand widths from the selected core's CAModel records."""
from bisect import bisect_right
from collections import Counter, defaultdict
import re

from capture_memory import DIRECT_UB, MODULES, REGISTER
from capture_trace import CORES, trace_file_match, source_events


BINARY = {"VADD", "VSUB", "VMUL", "VMAX", "VMIN", "VDIV", "VAND", "VOR"}
UNARY = {"MOVEV", "VEXP", "VMULS", "VADDS", "VMAXS", "VMINS", "VCONV", "VCOPY", "VNOT", "VBRCB"}
COMPARE = {"VCMPV", "VCMPVS"}
DECODE_PC = re.compile(r"(\d+): ccu D1 to I1 success\.isa pc:(0x[0-9a-fA-F]+)")


def contiguous_widths(op, detail, regs, counter, mask):
    """Return widths by address register. Unsupported layouts retain address-only hints."""
    if op == "MOV_UB_TO_UB":
        xm = regs.get("XM", 0)
        bursts, blocks = (xm >> 4) & 0xfff, (xm >> 16) & 0xffff
        if bursts and blocks and (bursts == 1 or xm >> 32 == 0):
            return {"XD": bursts * blocks * 32, "XN": bursts * blocks * 32}
        return {}
    if op not in BINARY | UNARY | COMPARE | {"VSEL"} or "XT" not in regs:
        return {}
    dtype = re.search(r"\bDtype:\s*[FBSU](16|32)\b", detail, re.I)
    conv = re.search(r"\bConv_type:\s*F(16|32)_F(16|32)R?\b", detail, re.I)
    if op == "VCONV" and conv:
        src, dst = (int(x) // 8 for x in conv.groups())
    elif op != "VCONV" and dtype:
        src = dst = int(dtype[1]) // 8
    else:
        return {}
    xt = regs["XT"].to_bytes(8, "little")
    if op == "VBRCB":
        # Eight elements per repeat, each replicated to one 32-byte block.
        if xt[:7] == bytes([1, 0, 0, 0, 8, 0, 0]) and xt[7]:
            return {"XN": xt[7] * 8 * src, "XD": xt[7] * 256}
        return {}
    if op in COMPARE:
        # DAV-C220 Compare/Compares with a UB destination ignores the vector mask.
        # Only accept the dense input / packed output layouts observed here.
        binary = op == "VCMPV"
        layout = [1, 1, 1, 0, 8, 8, 0] if binary else [1, 0, 1, 0, 0, 8, 0]
        if list(xt[:7]) != layout or not xt[7]:
            return {}
        return {"XD": xt[7] * (256 // src) // 8, "XN": xt[7] * 256,
                **({"XM": xt[7] * 256} if binary else {})}
    if counter is None or mask[0] is None:
        return {}
    lanes = 256 // max(src, dst)
    if op == "VSEL":
        # Mode bits select the predicate/data sources. Only the destination is
        # common to all three modes. Counter mode ignores the encoded repeat.
        if counter and mask[1] == 0 and 0 < mask[0] <= 192 * 1024 and xt[0] == 1 and xt[3] == 8:
            return {"XD": mask[0] * dst}
        return {}
    if op == "VCOPY" and counter:
        # Copy's counter is per repeat. It has 16-bit block strides and split
        # 12-bit repeat strides. Limit this decoder to the low-byte layouts.
        if mask[1] != 0 or not 0 < mask[0] <= lanes or not xt[7] or xt[1] or xt[3] or xt[6]:
            return {}
        row = mask[0] * src
        if xt[0] != 1 or (xt[7] > 1 and xt[4] * 32 != row):
            return {}
        widths = {"XD": row * xt[7]}
        if xt[2] in (0, 1):
            source_row = min(row, 32) if xt[2] == 0 else row
            if xt[7] == 1 or xt[5] == 0:
                widths["XN"] = source_row
            elif xt[5] * 32 == source_row:
                widths["XN"] = source_row * xt[7]
        return widths
    if counter:
        if mask[1] != 0 or xt[7] != 1 or not 0 < mask[0] <= 192 * 1024:
            return {}
        elements = mask[0]
        width = min(lanes, elements)
        repeats = (elements + lanes - 1) // lanes
    else:
        if lanes > 64 and mask[1] is None:
            return {}
        bits = (mask[0] | ((mask[1] or 0) << 64)) & ((1 << lanes) - 1)
        if not bits or bits & (bits + 1) or not xt[7]:
            return {}  # Sparse masks cannot be represented as a contiguous byte prefix.
        width, repeats = bits.bit_length(), xt[7]
        elements = width * repeats
    binary = op in BINARY
    operands = [("XD", dst, xt[0], xt[3] if binary else xt[4])]
    if op != "MOVEV":
        operands.append(("XN", src, xt[1] if binary else xt[2], xt[4] if binary else xt[5]))
    if binary:
        operands.append(("XM", src, xt[2], xt[5]))
    widths = {}
    for reg, size, block_stride, repeat_stride in operands:
        if reg not in regs or (width * size > 32 and block_stride != 1):
            continue
        if repeats == 1 or repeat_stride * 32 == width * size:
            widths[reg] = elements * size
        elif repeat_stride == 0:
            widths[reg] = width * size
    if op == "VCOPY" and (not {"XN", "XD"} <= widths.keys() or widths["XD"] % widths["XN"]):
        return {}
    return widths


def attach_vector_widths(paths, records, soc):
    if soc.lower() not in DIRECT_UB:
        return
    for path in paths:
        lane = trace_file_match(path)
        core = CORES[lane[2]]
        if path.name != "trace.json" or not core.startswith("AIV"):
            continue
        ccu = path.parent.parent.parent / "dump" / (path.parent.name + ".ccu_log.dump")
        if not ccu.is_file():
            continue
        by_pc = defaultdict(list)
        for rec, args in records:
            if rec["coreId"] != core:
                continue
            op = rec["mnemonic"]
            if ((op == "MOV_SPR_XN" and "SPR:CTRL" in args.get("detail", "")) or
                    (rec["pipe"] == "Vector" and op in BINARY | UNARY | COMPARE | {"VSEL", "MOVEMASK", "MOV_UB_TO_UB"})):
                by_pc[rec["pc"]].append((rec, args.get("detail", "")))
        # Scalar control writes may execute well ahead of queued vector operations.
        # CCU decode order binds CTRL and both mask halves to the issued instruction.
        order = []
        decoded = defaultdict(list)
        with ccu.open(encoding="utf-8", errors="replace") as log:
            for line in log:
                m = DECODE_PC.search(line)
                if m and m[2].lower() in by_pc:
                    pc = m[2].lower()
                    decoded[pc].append(int(m[1]))
                    order.append((int(m[1]), pc))
        counts = {pc: len(decoded[pc]) for pc in by_pc}
        if any(counts[pc] < len(rows) for pc, rows in by_pc.items() if rows[0][0]["mnemonic"] in ("MOV_SPR_XN", "MOVEMASK")):
            continue
        positions = Counter()
        for rows in by_pc.values():
            rows.sort(key=lambda pair: (pair[0]["startCycle"], pair[0]["seq"]))
        extra = {pc for pc, rows in by_pc.items() if counts[pc] > len(rows) and
                 rows[0][0]["mnemonic"] in ("MOV_SPR_XN", "MOVEMASK")}
        executed = {}
        popped = ccu.with_name(path.parent.name + ".instr_popped_log.dump")
        if extra and popped.is_file():
            visits = defaultdict(list)
            for cycle, _, _, name, args in source_events(popped, 1):
                pc = args["pc_addr"].lower()
                if pc in extra and name == by_pc[pc][0][0]["mnemonic"]:
                    visits[pc].append((cycle, args["detail"]))
            for pc, pops in visits.items():
                rows = by_pc[pc]
                if len(pops) != len(rows):
                    continue
                indices = [bisect_right(decoded[pc], cycle) - 1 for cycle, _ in pops]
                if min(indices) >= 0 and len(set(indices)) == len(rows) and all(
                    ''.join(detail.split()).rstrip(',').lower() == ''.join(row[1].split()).rstrip(',').lower()
                    for (_, detail), row in zip(pops, rows)
                ):
                    executed[pc] = {decoded[pc][i] for i in indices}
        counter, mask = None, [None, None]
        for cycle, pc in order:
            rows = by_pc[pc]
            if pc in executed and cycle not in executed[pc]:
                continue
            if counts[pc] != len(rows) and pc not in executed:
                op = rows[0][0]["mnemonic"]
                if op == "MOV_SPR_XN":
                    counter = None
                elif op == "MOVEMASK":
                    mask = [None, None]
                continue
            rec, detail = rows[positions[pc]]
            positions[pc] += 1
            regs = {k.upper(): int(v, 0) for k, v in REGISTER.findall(detail)}
            op = rec["mnemonic"]
            if op == "MOV_SPR_XN":
                counter = bool(regs["XN"] & (1 << 56)) if "XN" in regs else None
            elif op == "MOVEMASK":
                pos = re.search(r"\bPos:\s*([01])\b", detail)
                if pos:
                    mask[int(pos[1])] = regs.get("XN")
                else:
                    mask = [None, None]
            elif rec["endCycle"] > rec["startCycle"]:
                widths = contiguous_widths(op, detail, regs, counter, mask)
                mem = "UB" + core[-1]
                for hint in rec.get("localAccessHints", []):
                    addr = hint.get("offsetBytes")
                    registers = ["XD"] if hint["direction"] == "write" else (["XN", "XM"] if op in BINARY | {"VCMPV"} else ["XN"])
                    sizes = {widths.get(r) for r in registers if regs.get(r) == addr}
                    if hint["mem"] == mem and addr is not None and len(sizes) == 1:
                        size = sizes.pop()
                        if size and addr + size <= MODULES["directUB"][mem] * 1024:
                            hint["bytes"] = size
                            if op == "VCOPY" and registers == ["XN"] and (regs["XT"] >> 16) & 0xffff == 0 and size > 32:
                                hint["copyBlockBytes"] = 32
