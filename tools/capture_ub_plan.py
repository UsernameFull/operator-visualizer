"""Bind a BiSheng memory-display export to a matching CAModel executable."""
import argparse
import json
import re
import tempfile
from pathlib import Path

from capture_source import _elf, _sha


def export_plan(report, compiled, profiled):
    data = json.loads(report.read_bytes())
    kernel = data["Header"]["KernelName"]
    if kernel.endswith("_mix_aiv"):
        kernel = kernel[:-len("_mix_aiv")]
    with tempfile.TemporaryDirectory() as tmp:
        actual, entries, _ = _elf(profiled, kernel, Path(tmp))
        rebuilt, other_entries, _ = _elf(compiled, kernel, Path(tmp))
    if actual[:3] != rebuilt[:3] or actual[4] != rebuilt[4] or entries != other_entries:
        raise ValueError("Memory report executable differs from the profiled kernel")
    spans = {}
    for record in data["Record"]:
        if record.get("scope") != "ub" or record.get("status") != "success":
            continue
        for item in record["memory_info_array"]:
            bits = item["extent"]
            if not isinstance(bits, int) or bits <= 0 or bits % 8:
                continue
            buf = item["buffer"]
            name = buf.partition("=")[0].strip()
            shape = re.search(r"memref<([^,>]+)", buf)
            label = f"{name} {shape[1]}" if shape else name
            for offset in item["offset"]:
                if isinstance(offset, int) and offset >= 0:
                    spans.setdefault((offset, bits // 8), set()).add(label)
    if not spans:
        raise ValueError("No byte-addressable UB allocations in report")
    return dict(kernel=kernel, profiledBinarySha256=_sha(profiled), textSha256=actual[2],
                reportSha256=_sha(report), allocations=[
                    dict(offsetBytes=offset, sizeBytes=size, names=sorted(names))
                    for (offset, size), names in sorted(spans.items())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("report", "compiled-elf", "profiled-elf", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    plan = export_plan(args.report, args.compiled_elf, args.profiled_elf)
    args.output.write_text(json.dumps(plan, indent=2), encoding="utf-8")
