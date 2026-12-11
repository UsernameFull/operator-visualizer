"""Collect board PMU and per-subcore CAModel intervals for one executable workload."""
import argparse
import copy
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from capture_pmu import TABLES, rows
from capture_trace import CORES, trace_file_match
from import_capture import discover


def collect(args, root):
    profiler = shutil.which("msprof")
    if not profiler:
        raise ValueError("msprof was not found; load the target CANN environment")
    board_runner = args.runner.resolve()
    sim_runner = (args.sim_runner or args.runner).resolve()
    for path in (board_runner, sim_runner):
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"Expected an executable workload launcher: {path}")
    root.mkdir(parents=True, exist_ok=False)
    common = [f"--kernel-name={args.kernel}", "--launch-count=1"]
    commands = {
        "device": [profiler, "op", *common, "--warm-up=1",
                   "--aic-metrics=PipeUtilization,ResourceConflictRatio,Memory,L2Cache",
                   f"--output={root / 'device'}", f"--application={shlex.quote(str(board_runner))}"],
        "sim": [profiler, "op", "simulator", *common, f"--soc-version={args.soc}", "--dump=true",
                f"--output={root / 'sim'}", str(sim_runner)],
    }
    (root / "commands.json").write_text(json.dumps(dict(kernel=args.kernel, soc=args.soc,
        cwd=os.getcwd(), commands=commands), indent=2), encoding="utf-8")
    for stage, cmd in commands.items():
        log = root / f"{stage}.log"
        print(f"{stage}: {shlex.join(cmd)}\nLog: {log}", flush=True)
        with log.open("wb") as stream:
            result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise ValueError(f"{stage} exited with {result.returncode}; retained output at {root}, see {log}")


def finish(args, root):
    traces, _ = discover(root / "sim")
    groups = [(path, formats["json"]) for (path, core), formats in traces.items()
              if core == args.core and formats.get("json")]
    if len(groups) != 1:
        raise ValueError(f"Expected one per-subcore JSON trace set for core {args.core}; found {len(groups)}. "
                         "Check sim.log and the simulator/*/trace.json exports. Raw dumps remain available.")
    trace_dir, files = groups[0]
    sim_log = root / "sim.log"
    if sim_log.is_file():
        summary = sim_log.read_text(encoding="utf-8", errors="replace")
        expected = {lane for lane, duration in re.findall(
            rf"^\s*core{args.core}\.(cubecore0|veccore[01])\s+([\d.]+)\s+[\d.]+\s*$", summary, re.M)
                    if float(duration) > 0}
        present = {trace_file_match(path)[2] for path in files}
        if expected - present:
            raise ValueError(f"Missing interval traces for active simulator subcores: {sorted(expected - present)}")
    else:
        expected = set()
    _, boards = discover(root / "device")
    boards = [p for p in boards if any(r.get("Op Name") == args.kernel for r in rows(p / "OpBasicInfo.csv"))]
    if len(boards) != 1:
        raise ValueError(f"Expected one board CSV set for {args.kernel}; found {len(boards)}")
    board = boards[0]
    missing = [name for name in TABLES if not (board / name).is_file()]
    if missing:
        print(f"Board metrics not collected: {', '.join(missing)}", file=sys.stderr)
    if not (board / "PipeUtilization.csv").is_file() and not (board / "ResourceConflictRatio.csv").is_file():
        raise ValueError("Board capture has no pipeline activity or wait table")
    output = root / "profile.json"
    if output.exists():
        raise ValueError(f"Bundle already exists: {output}")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / "profile.json"
        cmd = [sys.executable, str(Path(__file__).with_name("import_capture.py")), str(root),
               "--trace-dir", str(trace_dir), "--pmu-dir", str(board), "--core", str(args.core),
               "--kernel", args.kernel, "--soc", args.soc, "--output", str(staged)]
        if args.block is not None:
            cmd.extend(["--block", str(args.block)])
        if args.source_map:
            cmd.extend(["--source-map", str(args.source_map)])
        elif args.debug_cache:
            # The cache and CANN executables are on the collector host.
            dump = trace_dir.parent / "dump"
            generated = Path(tmp) / "source-map.json"
            export = [sys.executable, str(Path(__file__).with_name("capture_source.py")),
                      "--trace-dir", str(trace_dir), "--kernel", args.kernel, "--core", str(args.core),
                      "--profiled-elf", str(dump / "aicore_binary.o"),
                      "--pc-base", (dump / "pc_start_addr.txt").read_text().strip(),
                      "--debug-cache", str(args.debug_cache), "--output", str(generated)]
            if args.source:
                export.extend(["--source", str(args.source), "--source-sha256", args.source_sha256 or ""])
            if args.source_debug_path:
                export.extend(["--source-debug-path", args.source_debug_path])
            if args.source_repo:
                export.extend(["--source-repo", str(args.source_repo), "--source-revision", args.source_revision or ""])
                if args.source_debug_root:
                    export.extend(["--source-debug-root", args.source_debug_root])
            subprocess.run(export, check=True)
            cmd.extend(["--source-map", str(generated)])
        subprocess.run(cmd, check=True)
        bundle = json.loads(staged.read_text(encoding="utf-8"))
        records = bundle["simTrace"]
        if not any(r["endCycle"] > r["startCycle"] for r in records):
            raise ValueError("No positive instruction durations in the selected JSON traces")
        if not bundle["onChipPmu"]["pipeMetrics"]:
            raise ValueError("No supported pipeline counters for the selected board block")
        seen = {r["coreId"] for r in records}
        timed = {r["coreId"] for r in records if r["endCycle"] > r["startCycle"]}
        if missing_lanes := {CORES[lane] for lane in expected} - timed:
            raise ValueError(f"Missing positive instruction durations for active subcores: {sorted(missing_lanes)}")
        for path in files:
            if CORES[trace_file_match(path)[2]] not in seen:
                print(f"No supported instruction records in {path}", file=sys.stderr)
        os.link(staged, output)
    print(f"{output}: {len(records)} instructions; {', '.join(sorted(seen))}; "
          f"PMU Block {bundle['onChipPmu']['blockId']}; cycle origin {bundle['captureSource']['cycleOrigin']}")


def run_batch(args, root):
    manifest = json.loads(args.stages.read_text(encoding="utf-8-sig"))
    stages = manifest.get("stages")
    if not isinstance(stages, list) or not stages:
        raise ValueError("Expected a nonempty stages array")
    jobs = {}
    for stage in stages:
        tag = stage.get("id", "")
        if not re.fullmatch(r"[\w-][\w.-]*", tag) or tag.casefold() in jobs:
            raise ValueError(f"Invalid or duplicate stage id: {tag}")
        job = copy.copy(args)
        job.kernel = stage.get("kernel")
        if not isinstance(job.kernel, str) or not job.kernel.strip():
            raise ValueError(f"Missing compiled kernel for stage {tag}")
        for key in ("runner", "sim_runner", "source_map", "debug_cache", "source", "source_repo"):
            if stage.get(key):
                setattr(job, key, (args.stages.parent / stage[key]).resolve())
        for key in ("source_sha256", "source_debug_path", "source_revision", "source_debug_root"):
            if stage.get(key):
                setattr(job, key, stage[key])
        if not job.runner and not args.finalize_only:
            raise ValueError(f"No runner for {tag}")
        jobs[tag.casefold()] = (job, root / "capture" / tag)
    if not args.finalize_only:
        root.mkdir(parents=True, exist_ok=False)
        (root / "stages.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    failures = []
    progress = root / "stage-progress.jsonl"
    def record(stage, state, message=""):
        with progress.open("a", encoding="utf-8") as stream:
            print(json.dumps(dict(stage=stage, state=state, detail=message), ensure_ascii=False), file=stream, flush=True)
    for job, directory in jobs.values():
        try:
            if args.finalize_only and (directory / "profile.json").is_file():
                existing = json.loads((directory / "profile.json").read_text(encoding="utf-8-sig"))
                if (existing.get("kernelName"), existing.get("socVersion")) != (job.kernel, job.soc):
                    raise ValueError("Existing profile identity differs from requested stage")
                record(directory.name, "complete")
                continue
            record(directory.name, "packaging" if job.finalize_only else "collecting")
            if not job.finalize_only:
                collect(job, directory)
            finish(job, directory)
            record(directory.name, "complete")
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            failures.append(f"{directory.name}: {exc}")
            record(directory.name, "failed", str(exc))
            print(failures[-1], file=sys.stderr, flush=True)
    if failures:
        raise ValueError(f"{len(failures)} stages incomplete; see stage logs under {root}")
    # Publish the complete batch atomically, including on a finalize-only retry.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        output = Path(tmp) / "profile.json"
        with output.open("w", encoding="utf-8") as stream:
            label = args.label or manifest.get("label") or root.name
            print('{"label":' + json.dumps(label, ensure_ascii=False) + ',"stages":[', file=stream)
            for i, (_, directory) in enumerate(jobs.values()):
                if i:
                    stream.write(",")
                stream.write('{"id":' + json.dumps(directory.name, ensure_ascii=False) + ',"profile":')
                with (directory / "profile.json").open(encoding="utf-8-sig") as profile:
                    shutil.copyfileobj(profile, stream)
                stream.write("}")
            stream.write("]}")
        os.replace(output, root / "profile.json")
    print(f"{root / 'profile.json'}: {len(jobs)} functions")


def show_status(root):
    if not root.is_dir():
        raise ValueError(f"Capture directory does not exist: {root}")
    index = root / "stages.json"
    if index.is_file():
        stages = [root / "capture" / s["id"] for s in json.loads(index.read_text(encoding="utf-8-sig"))["stages"]]
    elif (root / "capture").is_dir() and not (root / "capture" / "sim").is_dir():
        stages = sorted(p for p in (root / "capture").iterdir() if p.is_dir())
    else:
        stages = [root / "capture"] if (root / "capture" / "sim").is_dir() else [root]
    states = {}
    progress = root / "stage-progress.jsonl"
    if progress.is_file():
        with progress.open(encoding="utf-8") as stream:
            for line in stream:
                if line.endswith("\n"):
                    item = json.loads(line)
                    states[item["stage"]] = item["state"] + (f" ({item['detail']})" if item["detail"] else "")
    for stage in stages:
        present = [name for name in ("device.log", "sim.log", "profile.json") if (stage / name).is_file()]
        status = states.get(stage.name, "complete" if "profile.json" in present else "no recorded status")
        print(f"{stage.name}: {status}; {', '.join(present) or 'no collection output'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--kernel", help="Compiled kernel symbol")
    target.add_argument("--stages", type=Path, help="Batch JSON listing actual stage ids and compiled kernel names")
    parser.add_argument("--label", help="Display name of the whole batch (defaults to manifest label or run directory)")
    parser.add_argument("--status", action="store_true", help="List existing stage outputs without modifying or starting a capture")
    parser.add_argument("--soc", help="Target CANN simulator SoC")
    parser.add_argument("--output", type=Path, required=True, help="Fresh run directory")
    parser.add_argument("--runner", type=Path, help="Executable board workload launcher")
    parser.add_argument("--sim-runner", type=Path, help="Simulator launcher if the environment differs")
    parser.add_argument("--core", type=int, default=0, help="Simulator core group")
    parser.add_argument("--block", type=int, help="Board block (default: first collected)")
    mapping = parser.add_mutually_exclusive_group()
    mapping.add_argument("--source-map", type=Path, help="Apply an exported source map when packaging")
    mapping.add_argument("--debug-cache", type=Path, help="Generate the source map from a matching Triton debug cache on this host")
    parser.add_argument("--source", type=Path, help="Kernel Python file from the profiled source revision")
    parser.add_argument("--source-sha256", help="SHA-256 of this file recorded at build time")
    parser.add_argument("--source-debug-path", help="Original loc path if the Python source was relocated")
    parser.add_argument("--source-repo", type=Path, help="Git repository with upstream helper sources")
    parser.add_argument("--source-revision", help="Full upstream commit used for the build")
    parser.add_argument("--source-debug-root", help="Original repository root if the checkout was relocated")
    parser.add_argument("--finalize-only", action="store_true", help="Validate and package existing sim/ and device/ outputs")
    args = parser.parse_args()
    root = args.output.resolve()
    try:
        if args.status:
            return show_status(root)
        if not args.soc or not (args.stages or args.kernel):
            parser.error("--soc and one of --stages or --kernel are required for collection")
        if args.stages:
            return run_batch(args, root)
        if not args.finalize_only and not args.runner:
            parser.error("--runner is required for collection")
        if not args.finalize_only:
            collect(args, root)
        finish(args, root)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"collect_capture: {exc}\n")


if __name__ == "__main__":
    main()
