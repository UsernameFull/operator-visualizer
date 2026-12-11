"""Run in the original Triton environment: python export_triton_source.py CACHE_DIR KERNEL SOURCE.py > triton-source.json"""
import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace


def export(cache, kernel, source):
    from triton._C.libtriton import ir
    from triton.backends.ascend.compiler import AscendBackend, ttir_to_linalg
    from triton.backends.compiler import GPUTarget

    metadata = json.loads((cache / f"{kernel}.json").read_text())
    backend = AscendBackend(GPUTarget(**metadata["target"]))
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    ttir = cache / f"{kernel}.ttir"
    module = ir.parse_mlir_module(str(ttir), context)
    module.context = context
    ttir_to_linalg(module, metadata, SimpleNamespace(**metadata))
    adapter = cache / f"{kernel}.ttadapter"
    original = adapter.read_text().splitlines()
    if module.str_nodebug().splitlines() != original:
        raise ValueError("Lowered IR differs from captured .ttadapter")

    # Both printers traverse the same module. Ignore location definitions and
    # SSA names, which the debug printer derives from Python variable names.
    aliases = {}
    body = []
    for line in str(module).splitlines():
        match = re.fullmatch(r"(#loc\d*) = loc\((.*)\)", line)
        if match:
            aliases[match[1]] = match[2]
        else:
            body.append(line)
    def signature(line):
        return re.sub(r"%[\w.$-]+", "%", re.sub(r" loc\((?:[^()]|\([^()]*\))*\)", "", line)).strip()
    if list(map(signature, body)) != list(map(signature, original)):
        raise ValueError("Debug printer changed IR line layout")

    def python_line(ref):
        expr = aliases[ref]
        site = re.fullmatch(r'"([^"]+)":(\d+):\d+', expr)
        if site:
            return int(site[2]) if Path(site[1]) == source.resolve() else None
        # For an inlined library op, use the first user frame in the call chain.
        for child in re.findall(r"#loc\d*", expr):
            line = python_line(child)
            if line is not None:
                return line
        return None

    ir_to_source = {}
    regions = []
    for number, line in enumerate(body, 1):
        if line.lstrip().startswith(("module ", "func.func ", "scf.for ")) or " = linalg.reduce " in line:
            regions.append(number)
        site = re.search(r" loc\((#loc\d*)\)$", line)
        if site:
            row = python_line(site[1])
            owner = regions.pop() if line.lstrip().startswith("}") else number
            if row is not None:
                ir_to_source[owner] = row
                ir_to_source[number] = row

    text = source.read_text().splitlines()
    if not all(1 <= row <= len(text) for row in ir_to_source.values()):
        raise ValueError("Source line outside file")
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(fileName=source.name, lines=text, irToSource=ir_to_source,
                irSha256=sha(adapter), binarySha256=sha(cache / f"{kernel}.npubin"),
                ttirSha256=sha(ttir), sourceSha256=sha(source))


if __name__ == "__main__":
    print(json.dumps(export(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))))
