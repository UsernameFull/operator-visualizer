"""Run the upstream tilelang-sunrise MHA for board or simulator profiling."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", type=Path, help="upstream examples/ascend/flash_attention directory")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--capture-dir", type=Path, help="Retain native MLIR, ELF, allocation log and source spans")
    args = parser.parse_args()
    sys.path.insert(0, str(args.example.resolve()))
    if args.capture_dir and not os.environ.get("TILELANG_VIEWER_CAPTURE_WORKER"):
        out = args.capture_dir.resolve()
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise ValueError(f"Capture directory must be empty: {out}")
        env = {**os.environ, "TILELANG_CACHE_DIR": str(out / "cache"), "TVM_LOG_DEBUG": "1",
               "TILELANG_VIEWER_CAPTURE_WORKER": "1"}
        with (out / "build.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, *sys.argv], env=env, stdout=log, stderr=log, check=True)
        files = ("build.log", "kernel.mlir", "kernel.aibin", "tir-sites.json")
        hashes = {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in files}
        (out / "manifest.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
        return

    import tilelang
    import torch
    from example_mha import mha, ref_program

    configs = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    program = mha(128, args.seq_len)
    if args.capture_dir:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        from capture_tilelang_pto import compile_capture
        kernel = compile_capture(program, args.capture_dir.resolve(), configs)
    else:
        kernel = tilelang.compile(program, out_idx=-1, target="pto", pass_configs=configs)
    # Generate on CPU so the profiler sees only the attention launch.
    generator = torch.Generator().manual_seed(42)
    inputs = [torch.randn(args.seq_len, 128, dtype=torch.bfloat16, generator=generator).to("npu")
              for _ in range(3)]
    result = kernel(*inputs)
    torch.npu.synchronize()
    if args.check:
        expected = ref_program(*inputs).cpu()
        error = (result.cpu() - expected).abs().max() / expected.abs().max()
        print(f"relative max error = {error.item():.6f}", flush=True)
        if not error.item() < 0.05:
            raise ValueError("Failed upstream MHA numerical tolerance")


if __name__ == "__main__":
    main()
