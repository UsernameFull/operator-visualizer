"""Project CAModel DMA payloads onto local addresses; retain size-unknown access hints."""
import json
import re
from pathlib import Path


MODULES = json.loads(Path(__file__).with_name("memory-capacities.json").read_text(encoding="utf-8"))
DIRECT_UB = {"ascend910b3", "ascend910_93", "ascend_a3", "ascenda3", "910c", "910_93", "a3", "atlas a3"}
REGISTER = re.compile(r"\b(X[DNMT])\s*:\s*(?:X\d+\s*=\s*)?(0x[\da-f]+|\d+)\b", re.I)
ENDPOINT = re.compile(r"\b(Src|Dst)\s*:\s*([A-Z0-9]+)", re.I)
METHOD = ("按 CAModel 的源/目的模块、起始地址和 process_bytes 投影搬运字节。"
          "地址段为载荷范围推算；步幅、格式转换的输入宽度和仅有寄存器候选地址的访问可留空。")


def memory_name(label, core):
    if label in ("GM", "OUT"):
        return "GM"
    if label == "UB":
        return {"AIV-0": "UB0", "AIV-1": "UB1"}.get(core)
    if label in ("L0C16", "L0C32"):
        return "L0C"
    return label if label in ("L0A", "L0B", "L0C", "L1", "UB0", "UB1") else None


def add_hint(record, mem, direction, offset=None):
    access = {"mem": mem, "direction": direction}
    if offset is not None:
        access["offsetBytes"] = offset
    hints = record.setdefault("localAccessHints", [])
    if access not in hints:
        hints.append(access)


def aligned_gm_rows(opcode, regs, size, direction, soc):
    """A3 aligned GM/UB copy: XM describes burst count/length; XT holds the inter-burst gaps."""
    if soc.lower() not in DIRECT_UB or opcode != "MOV_SRC_TO_DST_ALIGN" or not {"XM", "XT"} <= regs.keys():
        return {}
    rows = (regs["XM"] >> 4) & 0xfff
    row_bytes = (regs["XM"] >> 16) & 0xffffffff
    gap = (regs["XT"] if direction == "read" else regs["XT"] >> 32) & 0xffffffff
    if rows > 1 and row_bytes * rows == size and gap:
        return dict(rowBytes=row_bytes, rowStrideBytes=row_bytes + gap)
    return {}


def resolve_cube_inputs(records_with_args, dump, caps):
    """Join a completed L0 load to the same matmul's decoded MMAD input, per bank and address."""
    ir = {(b["coreId"], b["pc"].lower()): b for b in dump.get("pcToIrMap", [])}
    plan = dump["memoryPlan"]
    latest = {}

    def bind(record, direction, region):
        ids = record.setdefault("memoryOperands", {"reads": [], "writes": []})[direction + "s"]
        if region["bufId"] not in ids:
            ids.append(region["bufId"])
        hints = [h for h in record.get("localAccessHints", []) if (h["mem"], h["direction"]) != (region["mem"], direction)]
        if hints:
            record["localAccessHints"] = hints
        else:
            record.pop("localAccessHints", None)

    for rec, args in sorted(records_with_args, key=lambda item: (item[0]["startCycle"], item[0]["seq"])):
        if rec["coreId"] != "AIC-0" or rec.get("timestampOnly"):
            continue
        detail = args.get("detail", "")
        binding = ir.get(("AIC-0", rec["pc"].lower()), {})
        if rec["pipe"] == "MTE1":
            target = re.search(r"\bDst:\s*(L0[AB])\b", detail)
            regs = {k.upper(): int(v, 16 if v.lower().startswith("0x") else 10) for k, v in REGISTER.findall(detail)}
            if target:
                latest[target[1]] = rec, binding, regs, detail, args.get("process_bytes")
            continue
        if rec["mnemonic"] != "MMAD":
            continue
        # CAModel JSON compacts adjacent register fields without commas.
        mma = re.search(r"dtype:\s*F(16|32)F32\s*XD:\s*(0x[\da-f]+)\s*XN:\s*(0x[\da-f]+)\s*XM:\s*(0x[\da-f]+)\s*XT:\s*(0x[\da-f]+)", detail, re.I)
        shapes = re.search(r"\blinalg\.matmul\b.*?ins\([^:]*:\s*tensor<(\d+)x(\d+)xf(16|32)>,\s*tensor<(\d+)x(\d+)xf(16|32)>", binding.get("opText") or "")
        if not mma or not shapes:
            continue
        m, k, bits, kb, n, bbits = map(int, shapes.groups())
        xt = int(mma[5], 16)
        if ((m, k, n) != tuple((xt >> shift) & 0xfff for shift in (0, 12, 24))
                or (k, bits) != (kb, bbits) or bits != int(mma[1])
                or min(m, k, n) <= 0 or m % 16 or n % 16 or k % (256 // bits)):
            continue
        for mem, addr, rows, cols in (("L0A", int(mma[3], 16), m, k), ("L0B", int(mma[4], 16), k, n)):
            previous = latest.get(mem)
            if not previous:
                continue
            load, origin, regs, layout, measured = previous
            if (regs.get("XD") != addr or load["endCycle"] > rec["startCycle"] or not origin.get("irLine")
                    or origin["irLine"] != binding.get("irLine")):
                continue
            size = rows * cols * (bits // 8)
            if addr + size > caps[mem] * 1024 or (measured not in (None, "") and str(measured).strip() != str(size)):
                continue
            matches = [b for b in plan if b["mem"] == mem and b["offsetKiB"] * 1024 == addr and b["sizeKiB"] * 1024 == size]
            if load["mnemonic"] == "LOAD_L1_TO_DST_3DV2":
                xm = regs.get("XM", 0)
                # Only full, unpadded 2-D tiles with matching load extents and element width.
                unit_window = regs.get("XT", 0) & 0xffffffffff == 0x1010101041
                if (not unit_window or (xm >> 16, xm & 0xffff) != ((m, k) if mem == "L0A" else (k, n))
                        or not re.search(rf"\bDtype:\s*[BF]{bits}\b", layout, re.I)):
                    continue
                known = load.get("memoryOperands", {}).get("writes", [])
                if known and not any(b["bufId"] in known for b in matches):
                    continue
                if not matches:
                    region = dict(bufId=f"{mem}/0x{addr:x}+{size}", mem=mem, offsetKiB=addr / 1024,
                                  sizeKiB=size / 1024, stream=mem[-1])
                    if any(b["bufId"] == region["bufId"] for b in plan):
                        continue
                    plan.append(region)
                    matches = [region]
                if len(matches) != 1:
                    continue
                bind(load, "write", matches[0])
                load["memoryInference"] = f"{mem} 装载与 MMAD 读取地址相符。按编译 IR 的 {rows}×{cols} 个 FP{bits} 元素推算为 {size} B。"
                # Preserve the L1 value's color only when the source is a known full tile.
                sources = [b for b in plan if b["mem"] == "L1" and b["offsetKiB"] * 1024 == regs.get("XN")
                           and b["sizeKiB"] * 1024 == size]
                if len(sources) == 1:
                    bind(load, "read", sources[0])
            if len(matches) == 1 and matches[0]["bufId"] in load.get("memoryOperands", {}).get("writes", []):
                bind(rec, "read", matches[0])


def enrich_memory(records_with_args, soc, compiler):
    caps = MODULES["directUB"] if soc.lower() in DIRECT_UB else (
        MODULES["ascend950"] if soc.lower() in ("ascend950", "950") else {})
    plan = {}
    gm_ranges = set()
    static_plan = (compiler or {}).get("memoryPlan", [])
    by_span = {}
    for region in static_plan:
        span = (region["mem"], region["offsetKiB"] * 1024, region["sizeKiB"] * 1024)
        by_span.setdefault(span, []).append(region["bufId"])
    for rec, args in records_with_args:
        if rec["mnemonic"].upper() in {"MOV_SPR_XN", "MOV_XD_SPR", "MOVEMASK", "BAR"}:
            continue
        detail = args.get("detail") or ""
        core = rec["coreId"]
        pipe = rec["pipe"]
        if pipe not in ("MTE1", "MTE2", "MTE3", "FixP", "Vector", "Cube"):
            continue
        # Source-side and destination-side operand lengths can differ after conversion.
        endpoints = {k.lower(): memory_name(v.upper(), core) for k, v in ENDPOINT.findall(detail)}
        regs = {k.upper(): int(v, 16 if v.lower().startswith("0x") else 10) for k, v in REGISTER.findall(detail)}
        has_operands = "memoryOperands" in rec
        if endpoints:
            payload = str(args.get("process_bytes", "")).strip()
            size = int(payload) if payload.isascii() and payload.isdigit() else 0
            operands = {"reads": [], "writes": []}
            for side, reg, direction in (("src", "XN", "read"), ("dst", "XD", "write")):
                mem = endpoints.get(side)
                addr = regs.get(reg)
                if not mem:
                    continue
                if mem == "GM":
                    if addr is not None and size and addr + size <= 2**53 - 1:
                        access = rec.setdefault("gmAccess", dict(direction=direction, address=addr, bytes=size))
                        if (access["direction"], access["address"], access["bytes"]) == (direction, addr, size):
                            access.update(aligned_gm_rows(rec["mnemonic"], regs, size, direction, soc))
                    continue
                if has_operands:
                    continue
                capacity = caps.get(mem, 0) * 1024
                valid_addr = addr is not None and addr < capacity
                if (not valid_addr or not size or addr + size > capacity
                        or (side == "src" and pipe == "FixP")
                        or re.search(r"\b(?:src|dst)?_?stride\s*[:=]\s*[1-9]", detail, re.I)):
                    add_hint(rec, mem, direction, addr if valid_addr else None)
                    continue
                if static_plan:
                    matches = by_span.get((mem, addr, size), [])
                    if len(matches) == 1:
                        operands[direction + "s"].append(matches[0])
                    else:
                        add_hint(rec, mem, direction, addr)
                    continue
                key = f"{mem}/0x{addr:x}+{size}"
                plan[key] = dict(bufId=key, mem=mem, offsetKiB=addr / 1024, sizeKiB=size / 1024,
                                 stream={"L0A": "A", "L0B": "B", "L0C": "C"}.get(mem, "Tmp"))
                operands[direction + "s"].append(key)
            if any(operands.values()):
                rec["memoryOperands"] = operands
        elif not has_operands and rec["mnemonic"] == "MMAD" and core == "AIC-0":
            for mem, direction in (("L0A", "read"), ("L0B", "read"), ("L0C", "write")):
                add_hint(rec, mem, direction)
        elif not has_operands and pipe == "Vector" and soc.lower() in DIRECT_UB:
            mem = memory_name("UB", core)
            # XM can be an immediate/scalar operand on vector-scalar instructions.
            operands = [("XD", "write"), ("XN", "read")]
            if rec["mnemonic"] in ("VADD", "VSUB", "VMUL", "VDIV", "VMAX", "VMIN", "VAND", "VOR"):
                operands.append(("XM", "read"))
            for reg, direction in operands:
                if reg in regs and regs[reg] < caps.get(mem, 0) * 1024:
                    add_hint(rec, mem, direction, regs[reg])
        access = rec.get("gmAccess") or {}
        addr, size = access.get("address"), access.get("bytes")
        if (access.get("direction") in ("read", "write") and isinstance(addr, int) and addr >= 0
                and isinstance(size, int) and size > 0 and addr + size <= 2**53 - 1):
            row = access.get("rowBytes", size)
            stride = access.get("rowStrideBytes", row)
            if row > 0 and size % row == 0 and stride >= row:
                gm_ranges.add((addr, addr + (size // row - 1) * stride + row, access["direction"], row, stride))

    if not plan and not gm_ranges and not compiler:
        return None
    dump = compiler if compiler is not None else dict(irFileName="", irTextLines=[], pcToIrMap=[], memoryPlan=[])
    if plan:
        dump["memoryPlan"] = list(plan.values())
        dump.setdefault("memorySource", {})["method"] = METHOD
    if gm_ranges and not dump.get("gmAllocations"):
        merged = []
        for lo, hi, direction, row, stride in sorted(gm_ranges):
            if merged and lo < merged[-1][1]:
                merged[-1][1] = max(hi, merged[-1][1])
                merged[-1][2].add(direction)
                merged[-1][3].append((lo, hi, row, stride))
            else:
                merged.append([lo, hi, {direction}, [(lo, hi, row, stride)]])
        groups = {}
        for lo, hi, directions, layouts in merged:
            group, stream = ("GM_Y", "Tmp") if len(directions) == 2 else (
                ("GM_A", "A") if "read" in directions else ("GM_Out", "Out"))
            entry = groups.setdefault(group, dict(title="GM " + "/".join(sorted(directions)), allocations=[]))
            allocation = dict(name=f"GM@0x{lo:x}", baseAddress=lo, sizeKiB=(hi - lo) / 1024,
                              stream=stream, detail="CAModel DMA payload range")
            if any(stride > row for _, _, row, stride in layouts):
                runs = sorted((addr - lo, addr - lo + row) for start, end, row, stride in layouts
                              for addr in range(start, end, stride))
                ranges = []
                for left, right in runs:
                    if ranges and left <= ranges[-1][1]:
                        ranges[-1][1] = max(ranges[-1][1], right)
                    else:
                        ranges.append([left, right])
                allocation.update(accessRanges=ranges, detail="按 GM 物理地址逐行显示，灰色间隔不计入访问范围。")
            entry["allocations"].append(allocation)
        dump["gmAllocations"] = groups
    if soc.lower() in DIRECT_UB and dump.get("pcToIrMap"):
        resolve_cube_inputs(records_with_args, dump, caps)
    return dump
