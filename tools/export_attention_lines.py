"""Export symbolized PCs: python export_attention_lines.py CAMODEL_PROFILE DEBUG_ELF TTADAPTER > pc-lines.json"""
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def function_ranges(elf):
    symbols = subprocess.check_output(["readelf", "-sW", elf], text=True)
    return {name: (int(addr, 16), int(size)) for addr, size, name in re.findall(
        r"\d+:\s+([\da-fA-F]+)\s+(\d+)\s+FUNC\s+GLOBAL\s+DEFAULT\s+\d+\s+(\S+)", symbols
    )}


def export(profile, debug, source):
    binary = profile / "dump/aicore_binary.o"
    functions = function_ranges(binary)
    if not functions or functions != function_ranges(debug):
        raise ValueError("Debug and profiled function ranges differ")
    with tempfile.TemporaryDirectory() as tmp:
        section = Path(tmp) / "text"
        def text_section(elf):
            subprocess.run(["llvm-objcopy", "--dump-section", f".text={section}", elf, Path(tmp) / "copy.o"], check=True)
            return section.read_bytes()
        code = text_section(binary)
        if not code or code != text_section(debug):
            raise ValueError("Debug and profiled machine code differ")

    base = int((profile / "dump/pc_start_addr.txt").read_text().strip(), 0)
    text = source.read_text().splitlines()
    matches = {}
    for core, block, function in (("AIC-0", "cubecore0", "_attn_fwd_mix_aic"),
                                  ("AIV-0", "veccore0", "_attn_fwd_mix_aiv"),
                                  ("AIV-1", "veccore1", "_attn_fwd_mix_aiv")):
        trace = json.loads((profile / f"simulator/core0.{block}/trace.json").read_text())
        start, size = functions[function]
        offsets = {int(e["args"]["pc_addr"], 0) - base for e in trace["traceEvents"]
                   if e.get("ph") == "X" and e.get("args", {}).get("pc_addr")}
        offsets = sorted(o for o in offsets if start <= o < start + size)
        rows = json.loads(subprocess.check_output(
            ["llvm-symbolizer", "--output-style=JSON", f"--obj={debug}", *map(hex, offsets)], text=True
        )) if offsets else []
        locations = {}
        for row in rows:
            frames = row.get("Symbol", [])
            if not frames:
                continue
            site = frames[-1]
            line = site["Line"]
            if Path(site["FileName"]).name == "kernel.ttadapter.mlir" and 1 <= line <= len(text):
                locations[hex(base + int(row["Address"], 0))] = line
        matches[core] = locations
    return dict(irFileName=source.name, irTextLines=text, locations=matches, source=dict(
        profile=profile.name, loadAddress=hex(base), binarySha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        textSha256=hashlib.sha256(code).hexdigest(), debugSha256=hashlib.sha256(debug.read_bytes()).hexdigest(),
        irSha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    ))


if __name__ == "__main__":
    print(json.dumps(export(*map(Path, sys.argv[1:]))))
