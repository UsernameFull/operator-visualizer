"""Read native VPTO vector address operands back through a private UB scratch range."""
import argparse
import array
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from capture_source import _sha
from collect_tilelang_addresses import checked, save
from export_tilelang_source import read_plan
from tilelang_address_probe import SSA, context, entry
from tilelang_probe_launch import normalize_launch
from tilelang_pto_pc import assemble, sites

TOOLS = Path(__file__).resolve().parent


def flat_index(code, prefix, loops, initial):
    pos = initial
    for j, (iv, lo, step, count) in enumerate(loops):
        p = f"{prefix}_{j}"
        code.extend([f"{p}lo = pto.constant {lo} : index", f"{p}n = pto.constant {count} : index",
                     f"{p}off = pto.subi {iv}, {p}lo : index"])
        digit = p + "off"
        if step != 1:
            code.extend([f"{p}step = pto.constant {step} : index",
                         f"{p}div = pto.divi {digit}, {p}step signed : index"])
            digit = p + "div"
        code.extend([f"{p}base = pto.muli {pos}, {p}n : index", f"{p}pos = pto.addi {p}base, {digit} : index"])
        pos = p + "pos"
    return pos


def operand(line, defs):
    scatter = re.search(rf"pto\.vsstb {SSA}, ({SSA}), ({SSA}), {SSA}, ({SSA}) : "
                        r"!pto.vreg<128xbf16>, !pto.ptr<bf16, ub>, i16, i16, !pto.mask<b16>", line)
    if scatter:
        stride = re.fullmatch(r"pto.constant (\d+) : i16", defs.get(scatter[2], ""))
        if not stride or int(stride[1]) < 1 or defs.get(scatter[3]) != 'pto.pset_b16 "PAT_VL128" : !pto.mask<b16>':
            raise ValueError("Unverified VSSTB stride or predicate")
        return "vsstb", 32, [], scatter[1], {"bursts": 8, "stride": 32*int(stride[1])}
    op = re.search(r"\bpto\.(vlds|vsts|vldsx2)\b", line)
    pair = re.search(rf"({SSA})\[({SSA})\]", line)
    if not op or not pair or "!pto.ptr<f32, ub>" not in line or "!pto.vreg<64xf32>" not in line:
        raise ValueError("Unsupported vector pointer or element layout")
    kind = op[1]
    dist = re.search(r'"(\w+)"', line)
    mode = dist[1] if dist else "NORM"
    width = {("vlds", "BRC_B32"): 4, ("vlds", "NORM"): 256, ("vlds", "NORM_B32"): 256,
             ("vldsx2", "DINTLV_B32"): 512, ("vsts", "NORM_B32"): 256, ("vsts", "1PT_B32"): 4}.get((kind, mode))
    if not width:
        raise ValueError("Unverified vector distribution")
    if kind == "vsts":
        mask = re.search(rf"\], ({SSA})", line)
        expected = "PAT_VL1" if width == 4 else "PAT_ALL"
        if not mask or defs.get(mask[1]) != f'pto.pset_b32 "{expected}" : !pto.mask<b32>':
            raise ValueError("Variable or unverified store mask")
    ptr, ix = pair.groups()
    offsets = [ix]
    while match := re.fullmatch(rf"pto.addptr ({SSA}), ({SSA}) : <f32, ub> -> <f32, ub>", defs.get(ptr, "")):
        ptr, offset = match.groups()
        offsets.append(offset)
    cast = re.fullmatch(rf"pto.castptr ({SSA}) : i64 -> !pto.ptr<f32, ub>", defs.get(ptr, ""))
    if not cast or defs.get(cast[1]) != "pto.constant 0 : i64":
        raise ValueError("Unverified UB pointer base")
    return kind, width, offsets, None, {}


def scope_program(lines, head, first, last, scratch, local_limit, base, flag, skipped, blocks):
    _, outer, section = context(lines, head, first)
    if not section.startswith("pto.section.vector"):
        raise ValueError("Expected a native vector section")
    p = f"%apv_vf{first}_"
    code, specs, words = [], [], 0
    for i in range(first, last):
        line = lines[i]
        op = re.search(r"\bpto\.(v(?:ld|st|sst|gather|scatter)\w*)\b", line)
        if not op:
            code.append(line)
            continue
        try:
            defs, loops, _ = context(lines, head, i)
            kind, width, offsets, cursor, geometry = operand(line, defs)
            inner = loops[len(outer):]
            if loops[:len(outer)] != outer or any(n <= 0 for _, _, _, n in loops):
                raise ValueError("Invalid loop domain")
        except ValueError as exc:
            skipped.append(dict(scope=first+1, line=i+1, op=op[1], reason=str(exc)))
            code.append(line)
            continue
        n = math.prod(loop[3] for loop in inner)
        q = f"{p}s{i}_"
        if cursor:
            code.extend([f"{q}cursor = pto.castptr {cursor} : !pto.ptr<bf16, ub> -> i64",
                         f"{q}bytes = pto.trunci {q}cursor : i64 -> i32"])
        else:
            addr = offsets[0]
            for j, off in enumerate(offsets[1:]):
                code.append(f"{q}sum{j} = pto.addi {addr}, {off} : index")
                addr = f"{q}sum{j}"
            code.extend([f"{q}off = pto.index_cast {addr} signed : index -> i32", f"{q}four = pto.constant 4 : i32",
                         f"{q}bytes = pto.muli {q}off, {q}four : i32"])
        code.extend([f"{q}zero = pto.constant 0 : index",
                     f'{q}mask = pto.pset_b32 "PAT_VL1" : !pto.mask<b32>',
                     f"{q}reg = pto.vdup {q}bytes, {q}mask : i32, !pto.mask<b32> -> !pto.vreg<64xi32>"])
        ix = flat_index(code, q, inner, q+"zero")
        code.extend([f"{q}base = pto.constant {scratch+words*4} : i64",
                     f"{q}log = pto.castptr {q}base : i64 -> !pto.ptr<i32, ub>",
                     f"{q}ptr = pto.addptr {q}log, {ix} : <i32, ub> -> <i32, ub>",
                     f'pto.vsts {q}reg, {q}ptr[{q}zero], {q}mask {{dist = "1PT_B32"}} : !pto.vreg<64xi32>, !pto.ptr<i32, ub>, !pto.mask<b32>', line])
        specs.append(dict(line=i+1, op=kind, width=width, inner=inner, word=words, count=n, **geometry))
        words += n
    if not specs:
        return lines[first:last], None
    words = (words + 63) // 64 * 64
    if scratch + words*4 > local_limit:
        raise ValueError(f"VF at line {first+1} needs {words*4} B scratch beyond byte {scratch}")
    # Initialize the scratch every invocation, including padding and untaken inner branches.
    init = [f"{p}base = pto.constant {scratch} : i64", f"{p}src = pto.castptr {p}base : i64 -> !pto.ptr<i32, ub>",
            f"{p}z = pto.constant 0 : index", f"{p}n = pto.constant {words} : index",
            f"{p}step = pto.constant 64 : index", "pto.vecscope {",
            f"  scf.for {p}iv = {p}z to {p}n step {p}step {{", f"    {p}empty = pto.constant -1 : i32",
            f'    {p}all = pto.pset_b32 "PAT_ALL" : !pto.mask<b32>',
            f"    {p}fill = pto.vdup {p}empty, {p}all : i32, !pto.mask<b32> -> !pto.vreg<64xi32>",
            f'    pto.vsts {p}fill, {p}src[{p}iv], {p}all {{dist = "NORM_B32"}} : !pto.vreg<64xi32>, !pto.ptr<i32, ub>, !pto.mask<b32>', "  }", "}"]
    code.extend([f"pto.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID{flag}>]",
                 f"pto.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID{flag}>]",
                 f"{p}blk = pto.get_block_idx", f"{p}lane = pto.get_subblock_idx", f"{p}two = pto.constant 2 : i64",
                 f"{p}pair = pto.muli {p}blk, {p}two : i64", f"{p}id = pto.addi {p}pair, {p}lane : i64",
                 f"{p}ix = pto.index_cast {p}id signed : i64 -> index"])
    pos = flat_index(code, p+"outer", outer, p+"ix")
    code.extend([f"{p}rel = pto.muli {pos}, {p}n : index", f"{p}off = pto.constant {base} : index",
                 f"{p}abs = pto.addi {p}rel, {p}off : index",
                 f"{p}dst = pto.addptr %apv_log, {p}abs : <i32, gm> -> <i32, gm>",
                 f"{p}size = pto.constant {words*4} : i64", f"{p}one = pto.constant 1 : i64", f"{p}zero = pto.constant 0 : i64",
                 f"pto.mte_ub_gm {p}src, {p}dst, {p}size nburst({p}one, {p}size, {p}size) l2_cache_ctl({p}zero)"
                 " {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1, 1, 0, 0, 0>} : !pto.ptr<i32, ub>, !pto.ptr<i32, gm>, i64, i64, i64, i64, i64",
                 f"pto.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID{flag}>]", f"pto.wait_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID{flag}>]"])
    invocations = math.prod(loop[3] for loop in outer)
    return init + code, dict(scope=first+1, outer=outer, base=base, words=words, sites=specs,
                             totalWords=blocks*2*invocations*words)


def program(lines, kernel, blocks, scratch, limit):
    head, types = entry(lines, kernel)
    text = "\n".join(lines)
    if "%apv_" in text or "pto.target_arch = \"a5\"" not in text:
        raise ValueError("Expected an uninstrumented A5 module")
    pair = r"(?:<PIPE_V>, <PIPE_MTE3>|<PIPE_MTE3>, <PIPE_V>)"
    used = {int(n) for n in re.findall(pair + r", <EVENT_ID(\d+)>", text)}
    for i, line in enumerate(lines):
        dyn = re.search(r"pto\.(?:set|wait)_flag_dyn\[" + pair + rf", ({SSA})\]", line)
        if not dyn:
            continue
        defs, _, _ = context(lines, head, i)
        def unwrap(name):
            expr = defs.get(name, "")
            while cast := re.match(rf"(?:pto\.index_cast|builtin\.unrealized_conversion_cast) ({SSA}) ", expr):
                expr = defs.get(cast[1], "")
            return expr
        expr = unwrap(dyn[1])
        masked = re.match(rf"pto\.and ({SSA}), ({SSA}) : i32", expr)
        for val in ([unwrap(k) for k in masked.groups()] if masked else [expr]):
            const = re.fullmatch(r"pto.constant ([0-7]) : (?:i32|index)", val)
            if const:
                used.update(range(int(const[1])+1))
                break
        else:
            raise ValueError("Cannot bound dynamic V/MTE3 event IDs")
    flag = next((i for i in reversed(range(8)) if i not in used), None)
    if flag is None:
        raise ValueError("No free V/MTE3 event ID")
    new, plans, skipped, end, words = [], [], [], 0, 0
    for first, last, kind, _ in sites(lines):
        if kind != "vecscope":
            continue
        new.extend(lines[end:first])
        local_skips = []
        try:
            code, plan = scope_program(lines, head, first, last, scratch, limit, words, flag, local_skips, blocks)
        except ValueError as exc:
            code, plan = lines[first:last], None
            local_skips = [dict(scope=first+1, line=i+1, op=m[1], reason=str(exc)) for i in range(first,last)
                           if (m := re.search(r"\bpto\.(v(?:ld|st|sst|gather|scatter)\w*)\b", lines[i]))]
        skipped.extend(local_skips)
        new.extend(code)
        if plan:
            words += plan["totalWords"]
            plans.append(plan)
        end = last
    new.extend(lines[end:])
    new[head] = new[head].replace(") attributes", ", %apv_log: !pto.ptr<i32, gm>) attributes", 1)
    if "%apv_log:" not in new[head] or not 0 < words <= 2**27:
        raise ValueError("Unsupported signature or diagnostic log size")
    return new, plans, skipped, types, words


def decode(raw, plans, blocks, scratch):
    result = []
    for plan in plans:
        outer = math.prod(x[3] for x in plan["outer"])
        for site in plan["sites"]:
            patterns, groups, hits = {}, defaultdict(list), 0
            for block in range(blocks):
                for lane in range(2):
                    ids = []
                    for iteration in range(outer):
                        index = (block*2+lane)*outer + iteration
                        at = plan["base"] + index*plan["words"] + site["word"]
                        values = tuple(raw[at:at+site["count"]])
                        extent = site["width"] + (site.get("bursts",1)-1)*site.get("stride",0)
                        if len(values) != site["count"] or any(a != -1 and not 0 <= a <= scratch-extent for a in values):
                            raise ValueError(f"Invalid address readback at line {site['line']}")
                        valid = sum(a >= 0 for a in values)
                        hits += valid
                        ids.append(patterns.setdefault(values,len(patterns)) if valid else -1)
                    if any(i >= 0 for i in ids):
                        groups[lane, tuple(ids)].append(block)
            result.append(dict(scope=plan["scope"], line=site["line"], op=site["op"], width=site["width"],
                               **{k:site[k] for k in ("bursts","stride") if k in site},
                               outer=[x[1:] for x in plan["outer"]], inner=[x[1:] for x in site["inner"]],
                               samples=list(patterns), hits=hits, groups=[
                                   dict(lane=lane, blocks=members, iterations=ids) for (lane,ids),members in groups.items()]))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("profile",type=Path)
    for name in ("pto-build","launch","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    a = cli.parse_args()
    source = json.loads(a.profile.read_text(encoding="utf-8-sig"))
    dump = source["compilerDump"]
    build = a.pto_build
    mlir, elf = build/"kernel.mlir", build/"kernel.aibin"
    meta = dump["lineTableSource"]
    lines = mlir.read_text(encoding="utf-8").splitlines()
    if _sha(mlir) != meta["mlirSha256"] or _sha(elf) != meta["profiledBinarySha256"] or lines != dump["irTextLines"]:
        raise ValueError("Baseline MLIR, ELF and source package must match")
    layout = json.loads(a.launch.read_text(encoding="utf-8-sig"))
    blocks = layout["blocks"]
    _, types = entry(lines,source["kernelName"])
    normalize_launch(layout,types,a.launch.parent)
    # Use the matching compiler allocation log, including allocations absent from the timeline.
    manifest = json.loads((build/"manifest.json").read_text(encoding="utf-8"))
    if any(manifest.get(n) != _sha(build/n) for n in ("build.log","kernel.mlir","kernel.aibin")):
        raise ValueError("Compiler allocation log and baseline build must match")
    caps = json.loads((TOOLS/"memory-capacities.json").read_text())["ascend950"]
    allocations = read_plan((build/"build.log").read_text(encoding="utf-8"),caps)
    ends = [start+size for banks,start,size in allocations.values() if "UB0" in banks or "UB1" in banks]
    if not ends or layout.get("dynamicUbBytes", 0) <= 0:
        raise ValueError("Need the recorded dynamic UB extent and compiler UB plan")
    used = max(layout["dynamicUbBytes"],max(ends))
    scratch = (used+255)//256*256
    limit = min(caps["UB0"],caps["UB1"])*1024
    transformed, plans, skipped, types, words = program(lines,source["kernelName"],blocks,scratch,limit)
    root = a.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    save(root/"sites.json",plans)
    shutil.copyfile(elf,root/"baseline.aibin")
    (root/"probe.mlir").write_text("\n".join(transformed)+"\n",encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            shutil.copyfile(assemble(transformed,Path(tmp)),root/"probe.aibin")
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(exc.stderr) from exc
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    checked(["g++","-shared","-fPIC","-O2",TOOLS/"tilelang_probe_launch.cpp","-I"+str(cann/"include"),
             "-L"+str(cann/"lib64"),"-lascendcl","-o",root/"launch.so"],root,"host-build.log")
    launch = dict(abi=layout,types=types,symbol=source["kernelName"],records=words//2)
    runner = [sys.executable,TOOLS/"tilelang_probe_launch.py",root]
    save(root/"launch.json",launch)
    checked([*runner,"baseline"],root,"baseline.log")
    layout["dynamicUbBytes"] = scratch + 4*max(p["words"] for p in plans)
    save(root/"launch.json",launch)
    checked([*runner,"probe"],root,"probe.log")
    outputs = (root/"probe-outputs.json").read_bytes()
    if outputs != (root/"baseline-outputs.json").read_bytes():
        raise ValueError("Marked kernel outputs differ")
    raw = array.array("i")
    raw.frombytes((root/"readback.bin").read_bytes())
    if sys.byteorder != "little" or raw.itemsize != 4 or len(raw) != words:
        raise ValueError("Invalid i32 device readback")
    data = decode(raw,plans,blocks,scratch)
    if not any(s["hits"] for s in data):
        raise ValueError("No VF address records written")
    report = dict(baselineBinarySha256=_sha(elf), mlirSha256=_sha(mlir), probeBinarySha256=_sha(root/"probe.aibin"),
                  readbackSha256=_sha(root/"readback.bin"), outputHashes=json.loads(outputs), blocks=blocks,
                  sites=data, skipped=skipped)
    save(root/"vf-accesses.json",report)
    save(root/"viewer.json",dict(source,vfAccessCapture=report))
    print(f"{sum(s['hits'] for s in data)} device addresses, {sum(bool(s['hits']) for s in data)} active sites, {len(skipped)} skipped")


if __name__ == "__main__":
    main()
