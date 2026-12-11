"""Verify static PTO source sites against one profiled VPTO binary.

CANN 9.2 VPTO omits DWARF. Reproduce the original ELF, then compile offline
single-site variants. Verify a substitution or a bracketed DMA against the
function's full pipe sequence. For transpose toggles, verify that the entire
text section changes only the expected load instruction bits.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import tempfile

from capture_source import _sha


OPCODES = {
    "set_flag": "SET_FLAGI", "wait_flag": "WAIT_FLAGI",
    "set_flag_dyn": "SET_FLAG", "wait_flag_dyn": "WAIT_FLAG",
    "set_intra_block": "SET_INTRA_BLOCK", "wait_intra_block": "WAIT_INTRA_BLOCK",
    "mad": "MMAD", "vecscope": "VF", "mte_l0c_ub": "FIX_L0C_TO_UB",
    "mte_gm_l1_frac": "MOV_OUT_TO_L1_MULTI_", "mte_l1_l0a": "LOAD_L1_TO_L0A",
    "mte_l1_l0b": "LOAD_L1_TO_L0B", "mte_ub_l1": "MOV_UB_TO_L1",
    "mte_ub_gm": "MOV_UB_TO_OUT",
}


def run(*args):
    return subprocess.run(args, check=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True).stdout


def assemble(lines, work):
    src, obj, lib, binary = (work / n for n in ("kernel.mlir", "fat.o", "lib.so", "device.o"))
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run("ptoas", "--pto-arch=a5", "--pto-backend=vpto", str(src), "-o", str(obj))
    run("bisheng", "-fPIC", "-shared", "--cce-fatobj-link", "-o", str(lib), str(obj))
    run("llvm-objcopy", "--dump-section", f".aicore_binary={binary}", str(lib), str(work / "copy.so"))
    return binary


def instructions(binary, kernel, vf_lengths=False):
    result = {}
    body = None
    for line in run("llvm-objdump", "-d", "--section=.text", str(binary)).splitlines():
        symbol = re.fullmatch(r"[\da-f]+ <([^>]+)>:", line)
        if symbol:
            body = None
            if symbol[1] in (kernel, kernel + "_mix_aic", kernel + "_mix_aiv"):
                body = result.setdefault(symbol[1], [])
            continue
        match = re.match(r"\s*([\da-f]+):\s+[\da-f]+\s+([\w.]+)\s*(.*)", line)
        if body is None or not match or not match[2].startswith(tuple(OPCODES.values())):
            continue
        # Preserve immediate IDs, pipe and data types. Register allocation and
        # absolute branch annotations can change when an operand disappears.
        args = match[3].split("<")[0].strip()
        signature = match[2], tuple(re.findall(r"#-?\d+", args)) if vf_lengths or match[2] != "VF" else ()
        body.append((int(match[1], 16), signature))
    return result


def sites(lines):
    section = None
    for i, line in enumerate(lines):
        if "pto.section." in line:
            section = "aic" if "section.cube" in line else "aiv"
        match = re.match(r"\s*pto\.(\w+)\b", line)
        if not section or not match or match[1] not in OPCODES:
            continue
        end = i + 1
        if match[1] == "vecscope":
            indent = line.index("pto.")
            end = next(j + 1 for j in range(end, len(lines)) if lines[j] == " " * indent + "}")
        yield i, end, match[1], section


def text_words(binary, work):
    section = work / "text.bin"
    run("llvm-objcopy", "--dump-section", ".text=" + str(section), str(binary), str(work / "text.o"))
    return section.read_bytes()


def fixpipe_destinations(binary, kernel):
    """Recover immediate UB destinations only when every incoming path defines that register."""
    code = {}
    inside = False
    for line in run("llvm-objdump", "-d", "--section=.text", str(binary)).splitlines():
        symbol = re.fullmatch(r"[\da-f]+ <([^>]+)>:", line)
        if symbol:
            inside = symbol[1] in (kernel, kernel + "_mix_aic")
            continue
        ins = re.match(r"\s*([\da-f]+):\s+([\da-f]+)\s+([\w.]+)\s*(.*)", line)
        if inside and ins:
            code[int(ins[1], 16)] = ins[3], ins[4], len(ins[2]) // 2
    incoming = {}
    for pc, (op, args, size) in code.items():
        if op.startswith("JUMP"):
            dest = re.match(r"#(\d+)\s+<", args)
            if op not in ("JUMPI", "JUMPCI") or not dest:
                return {}
            incoming.setdefault(int(dest[1]), []).append(pc)
        if op != "JUMPI":
            incoming.setdefault(pc + size, []).append(pc)

    def constants(pc, reg, path):
        parents = incoming.get(pc, [])
        if not parents or pc in path or len(path) > 48:
            return set()
        values = set()
        for prev in parents:
            op, args, _ = code[prev]
            operands = [s.strip() for s in args.split(",")]
            if op == "MOVI" and operands[0] == reg and re.fullmatch(r"#\d+", operands[1]):
                values.add(int(operands[1][1:]))
                continue
            movk = op == "MOVK" and operands[0] == reg
            if (not movk and re.search(r"\b" + reg + r"\b", args) and
                    not op.startswith(("ST_IO.", "CMP."))):
                return set()
            if op.startswith(("CALL", "RET", "LOOP", "ENDLOOP")):
                return set()
            before = constants(prev, reg, path | {pc})
            if not before:
                return set()
            if movk:
                shift = int(operands[2][1:]) * 16
                imm = int(operands[1][1:])
                before = {(v & ~(0xffff << shift)) | (imm << shift) for v in before}
            values.update(before)
        return values

    result = {}
    for pc, (op, args, _) in code.items():
        dest = re.match(r"\[(X\d+)\],", args)
        if op.startswith("FIX_L0C_TO_UB") and dest:
            values = constants(pc, dest[1], set())
            if values:
                result[hex(pc)] = sorted(values)
    return result


def transpose_pcs(lines, i, kernel, symbol, kind, base, original_text):
    # A transpose toggle can identify the load even when deleting it reschedules other pipes.
    alternate = {"true": "false", "false": "true"}
    switch = re.search(r"transpose = (true|false)", lines[i])
    if not switch:
        return []
    before, after = switch[1], alternate[switch[1]]
    variant = lines.copy()
    variant[i] = lines[i][:switch.start(1)] + after + lines[i][switch.end(1):]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        elf = assemble(variant, work)
        changed_text = text_words(elf, work)
        if len(original_text) != len(changed_text):
            return []
        diffs = [pc for pc in range(0, len(original_text), 4)
                 if original_text[pc:pc+4] != changed_text[pc:pc+4]]
        changed = dict(instructions(elf, kernel).get(symbol, []))
    original = dict(base[symbol])
    for pc in diffs:
        opcode, flags = original.get(pc, ("", ()))
        if (not opcode.startswith(OPCODES[kind]) or not flags or
                flags[-1] != ("#1" if before == "true" else "#0") or
                changed.get(pc) != (opcode, (*flags[:-1], "#1" if after == "true" else "#0")) or
                # Exactly one opcode bit may change, leaving register operands intact.
                bin(int.from_bytes(original_text[pc:pc+4], "little") ^
                    int.from_bytes(changed_text[pc:pc+4], "little")).count("1") != 1):
            return []
    return diffs


def build_map(mlir, elf, kernel, workers, selected_lines=None):
    lines = mlir.read_text(encoding="utf-8").splitlines()
    with tempfile.TemporaryDirectory() as tmp:
        rebuilt = assemble(lines, Path(tmp))
        if _sha(rebuilt) != _sha(elf):
            raise ValueError("Native PTO MLIR does not reproduce the captured ELF byte for byte")
        original_text = text_words(elf, Path(tmp))
    base = instructions(elf, kernel)
    def probe(site):
        i, end, kind, core = site
        pipes = ("MTE2", "MTE1") if core == "aic" else ("MTE3", "V")
        sym = kernel + "_mix_" + core
        if sym not in base and kernel in base:
            sym = kernel
        if kind in ("mte_l1_l0a", "mte_l1_l0b"):
            matches = transpose_pcs(lines, i, kernel, sym, kind, base, original_text)
            if matches:
                return [(core, hex(pc), i + 1) for pc in matches]
        original = [sig for _, sig in base[sym]]
        opcode = "SET_FLAGI." + ".".join(pipes)
        flags = [n for n in reversed(range(8)) if (opcode, (f"#{n}",)) not in original]
        if not flags:
            return []
        flag = flags[0]
        marker = f"pto.set_flag[<PIPE_{pipes[0]}>, <PIPE_{pipes[1]}>, <EVENT_ID{flag}>]"
        signature = (opcode, (f"#{flag}",))
        with tempfile.TemporaryDirectory() as tmp:
            obj = assemble(lines[:i] + [marker] + lines[end:], Path(tmp))
            variant = [s for _, s in instructions(obj, kernel)[sym]]
        changed = [j for j, s in enumerate(variant) if s == signature]
        if (not changed or len(original) != len(variant) or
                any(v != signature and v != o for v, o in zip(variant, original)) or
                any(not original[j][0].startswith(OPCODES[kind]) for j in changed)):
            # Bracket a retained DMA when removing it changes scheduling. Accept only
            # intact triplets and the exact original pipe sequence after stripping the markers.
            if not (kind.startswith("mte_") or kind == "mad") or len(flags) < 2:
                return []
            closing = (opcode, (f"#{flags[1]}",))
            end_marker = marker.replace(f"EVENT_ID{flag}", f"EVENT_ID{flags[1]}")
            with tempfile.TemporaryDirectory() as tmp:
                obj = assemble(lines[:i] + [marker] + lines[i:end] + [end_marker] + lines[end:], Path(tmp))
                bracketed = [s for _, s in instructions(obj, kernel)[sym]]
            if [s for s in bracketed if s not in (signature, closing)] != original:
                # Independent scalar/transfer scheduling can shift around a cube
                # operation. Require both a replacement and matching brackets at
                # the same ordinal in the intact sequence of all MMADs.
                if kind == "mad":
                    js = [j for j, s in enumerate(original) if s[0].startswith(OPCODES[kind])]
                    seq = [original[j] for j in js]
                    marked = [s for s in bracketed if s in (signature, closing) or s[0].startswith(OPCODES[kind])]
                    subst = [s for s in variant if s == signature or s[0].startswith(OPCODES[kind])]
                    for n, j in enumerate(js):
                        if (marked == seq[:n] + [signature, seq[n], closing] + seq[n+1:] and
                                subst == seq[:n] + [signature] + seq[n+1:]):
                            return [(core, hex(base[sym][j][0]), i + 1)]
                return []
            changed, j, ordinal = [], 0, 0
            while j < len(bracketed):
                if bracketed[j] == signature:
                    if (j+2 >= len(bracketed) or bracketed[j+2] != closing or
                            not bracketed[j+1][0].startswith(OPCODES[kind])):
                        return []
                    changed.append(ordinal)
                    j += 3
                elif bracketed[j] == closing:
                    return []
                else:
                    j += 1
                ordinal += 1
        return [(core, hex(base[sym][j][0]), i + 1) for j in changed]

    found = {"aic": {}, "aiv": {}}
    ambiguous = set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        selected = (site for site in sites(lines) if selected_lines is None or site[0] + 1 in selected_lines)
        for matches in pool.map(probe, selected):
            for core, pc, line in matches:
                if pc in found[core] and found[core][pc] != line:
                    ambiguous.add((core, pc))
                else:
                    found[core][pc] = line
    for core, pc in ambiguous:
        del found[core][pc]
    # Adjacent vector scopes can lower to a single VF call. Verify the whole run
    # between two offline markers with all original VF instruction lengths intact.
    # Inserting a marker inside a fused call would split it into additional calls.
    groups = []
    for site in sites(lines):
        if site[2] != "vecscope":
            continue
        if groups and not any(line.strip() for line in lines[groups[-1][-1][1]:site[0]]):
            groups[-1].append(site)
        else:
            groups.append([site])
    sym = kernel + "_mix_aiv" if kernel + "_mix_aiv" in base else kernel
    scope_pcs = {}
    if groups and sym in base:
        # VF's immediate is the callee instruction count; retain it in this check.
        sequence = instructions(elf, kernel, vf_lengths=True)[sym]
        vf = [(pc, sig) for pc, sig in sequence if sig[0] == "VF"]
        opcode = "SET_FLAGI.MTE3.V"
        flags = [n for n in range(8) if all(sig != (opcode, (f"#{n}",)) for _, sig in sequence)]
        if len(flags) >= 2:
            marks = [(opcode, (f"#{n}",)) for n in flags[:2]]
            marker = [f"pto.set_flag[<PIPE_MTE3>, <PIPE_V>, <EVENT_ID{n}>]" for n in flags[:2]]
            for group in groups:
                starts = [s[0] + 1 for s in group]
                if selected_lines is not None and not selected_lines.intersection(starts):
                    continue
                if len(group) == 1 and starts[0] in found["aiv"].values():
                    continue
                lo, hi = group[0][0], group[-1][1]
                with tempfile.TemporaryDirectory() as tmp:
                    variant = assemble(lines[:lo] + marker[:1] + lines[lo:hi] + marker[1:] + lines[hi:], Path(tmp))
                    seq = [sig for _, sig in instructions(variant, kernel, vf_lengths=True)[sym]
                           if sig[0] == "VF" or sig in marks]
                if [s for s in seq if s not in marks] != [sig for _, sig in vf]:
                    continue
                if any(seq.count(s) != 1 for s in marks) or seq.index(marks[1]) != seq.index(marks[0]) + 2:
                    continue
                ordinal = seq.index(marks[0])
                pc = hex(vf[ordinal][0])
                if ("aiv", pc) in ambiguous or pc in scope_pcs or (pc in found["aiv"] and found["aiv"][pc] not in starts):
                    continue
                if len(starts) == 1:
                    found["aiv"][pc] = starts[0]
                else:
                    # Each input scope must contribute instructions to this particular call.
                    signatures = [sig for _, sig in vf]
                    for begin, end, _, _ in group:
                        with tempfile.TemporaryDirectory() as tmp:
                            variant = assemble(lines[:begin] + lines[end:], Path(tmp))
                            shorter = [sig for _, sig in instructions(variant, kernel, vf_lengths=True)[sym]
                                       if sig[0] == "VF"]
                        if (len(shorter) != len(signatures) or shorter[:ordinal] != signatures[:ordinal] or
                                shorter[ordinal+1:] != signatures[ordinal+1:] or
                                shorter[ordinal] == signatures[ordinal]):
                            break
                    else:
                        found["aiv"].pop(pc, None)
                        scope_pcs[pc] = starts
    return dict(binarySha256=_sha(elf), mlirSha256=_sha(mlir), offsets=found, fusedVectorScopes=scope_pcs,
                fixUbOffsets=fixpipe_destinations(elf, kernel))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("mlir", "elf", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--kernel", default="main_kernel")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    try:
        result = build_map(a.mlir, a.elf, a.kernel, a.workers)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(exc.stderr) from exc
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
