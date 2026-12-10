import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "tools" / "import_capture.py"


class CaptureImportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "profile.json"

    def run_cli(self, *args, directory=None, success=True):
        result = subprocess.run([sys.executable, str(CLI), str(directory or self.root), *map(str, args)],
                                cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stderr)
        return result

    def test_real_mixed_dump(self):
        directory = ROOT / "tests/fixtures/dot-bias"
        self.run_cli("--output", self.out, directory=directory)
        bundle = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertEqual(bundle["kernelName"], "triton_dot_2_Bias")
        self.assertEqual(bundle["captureSource"]["cycleOrigin"], 210920)
        self.assertEqual(len(bundle["simTrace"]), 275)
        self.assertTrue(all(r["startCycle"] == r["endCycle"] and r["timestampOnly"] for r in bundle["simTrace"]))
        self.assertEqual(bundle["onChipPmu"]["resourceConflict"]["0"]["cube0"]["aic_cube_wait_ratio"], 0.187037)
        self.assertNotIn("stallPct", bundle["onChipPmu"]["pipeMetrics"][0])

    def test_load3d_size_requires_matching_ir_tile_and_cube_reader(self):
        load = dict(name="LOAD_L1_TO_DST_3DV2", ph="X", pid=1, ts=1, dur=0.1,
                    args=dict(pc_addr="0x10", detail="Src:L1,Dst:L0A,XD:X2=0x8000,XN:X17=0x1800,"
                                                     "XM:X28=0x100020,XT:X27=0x20001010101041,Dtype:B32"))
        sample = [dict(name="process_name", ph="M", pid=i, args=dict(name=lane))
                  for i, lane in [(1, "MTE1"), (2, "CUBE")]]
        ir = "linalg.matmul ins(%a, %b : tensor<16x32xf32>, tensor<32x16xf32>) outs(%c : tensor<16x16xf32>)"
        (self.root / "pc-lines.json").write_text(json.dumps(dict(irFileName="test.mlir", irTextLines=[ir],
                                                                 locations={"AIC-0": {"0x10": 1, "0x14": 1}})))
        for addr, expected in [("0x8000", True), ("0x0", False)]:
            mma = dict(name="MMAD", ph="X", pid=2, ts=2, dur=0.1, args=dict(pc_addr="0x14",
                       detail=f"dtype:F32F32XD:0x400XN:{addr}XM:0x8000XT:0x10020010id:7"))
            (self.root / "core0.cubecore0.json").write_text(json.dumps(dict(traceEvents=[*sample, load, mma])))
            output = self.root / f"profile-{addr}.json"
            self.run_cli("--soc", "Ascend910B3", "--freq-ghz", 1.8, "--output", output)
            writer, reader = json.loads(output.read_bytes())["simTrace"]
            self.assertEqual("memoryInference" in writer, expected)
            if expected:
                self.assertEqual(writer["memoryOperands"]["writes"], ["L0A/0x8000+2048"])
                self.assertEqual(reader["memoryOperands"]["reads"], writer["memoryOperands"]["writes"])
            else:
                self.assertNotIn("memoryOperands", writer)
                self.assertIn(dict(mem="L0A", direction="write", offsetBytes=0x8000), writer["localAccessHints"])

    def test_vector_interval_and_source(self):
        sample = {"traceEvents": [
            {"name": "process_name", "ph": "M", "pid": 9, "args": {"name": "VECTOR"}},
            {"name": "VADD", "ph": "X", "pid": 9, "ts": 7, "dur": 0.25,
             "args": {"pc_addr": "0x10", "memoryOperands": {"reads": ["x"], "writes": ["y"]}}},
        ]}
        (self.root / "core0.veccore0.json").write_text(json.dumps(sample))
        # An alternate export of the same run must not double-count this instruction.
        (self.root / "core0.veccore0.instr_log.dump").write_text(
            "[info] [100] (PC: 0x10) VEC : (Binary: 0x1) VADD")
        (self.root / "pc-lines.json").write_text(json.dumps({
            "irFileName": "vec_add.mlir", "irTextLines": ["vector.add"], "locations": {"AIV-0": {"0x10": 1}}}))
        self.run_cli("--soc", "Ascend910B3", "--freq-ghz", 1.8, "--output", self.out)
        bundle = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertEqual(bundle["captureSource"]["cycleOrigin"], 12600)
        self.assertNotIn("onChipPmu", bundle)
        [rec] = bundle["simTrace"]
        self.assertEqual((rec["pipe"], rec["startCycle"], rec["endCycle"]), ("Vector", 0, 450))
        self.assertNotIn("timestampOnly", rec)
        self.assertEqual(rec["memoryOperands"]["writes"], ["y"])
        self.assertEqual(bundle["compilerDump"]["pcToIrMap"][0]["irLine"], 1)
        self.assertEqual(bundle["compilerDump"]["memoryPlan"], [])

    def test_mismatched_capture_identity(self):
        sim = self.root / "sim"
        sim.mkdir()
        (sim / "core0.veccore0.instr_log.dump").write_text(
            "[info] [100] (PC: 0x10) VEC : (Binary: 0x1) VADD")
        (self.root / "sim.log").write_text("Start profiling on kernel: first\n")
        device = self.root / "device"
        device.mkdir()
        (device / "OpBasicInfo.csv").write_text("Op Name,Current Freq\nsecond,1800\n")
        (device / "PipeUtilization.csv").write_text("block_id,sub_block_id,aiv_vec_ratio\n0,vector0,0.2\n")
        error = self.run_cli("--output", self.out, "--soc", "Ascend910B3", success=False)
        self.assertIn("conflicting values", error.stderr)
        self.assertFalse(self.out.exists())

    def test_multiple_runs_and_missing_pmu(self):
        for directory in ("run1", "run2"):
            path = self.root / directory
            path.mkdir()
            (path / "OpBasicInfo.csv").write_text("Op Name,Current Freq\nvec,1800\n")
            (path / "ResourceConflictRatio.csv").write_text(
                "block_id,sub_block_id,aiv_vec_wait_ratio,aiv_mte2_wait_ratio\n3,vector0,0,NA\n")
        listing = self.run_cli("--list").stdout
        self.assertIn("run1", listing)
        self.assertIn("run2", listing)
        self.run_cli("--soc", "Ascend910B3", "--output", self.out, success=False)
        self.assertFalse(self.out.exists())
        self.run_cli("--pmu-dir", "run2", "--soc", "Ascend910B3", "--output", self.out)
        bundle = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertEqual(bundle["simTrace"], [])
        self.assertEqual(bundle["onChipPmu"]["pipeMetrics"], [{"trackIdx": 7, "waitPct": 0}])
        self.assertNotIn("gmReadGBs", bundle["onChipPmu"])
        self.assertEqual(bundle["onChipPmu"]["blockId"], 3)

    def test_l2_rate_requires_paired_block_counters(self):
        header = "block_id,sub_block_id,aic_r0_cache_hit,aic_r0_cache_miss_allocate\n"
        path = self.root / "L2Cache.csv"
        for hit, miss, rate in [("0", "5", 0), ("5", "0", 100), ("4", "1", 80),
                               ("0", "0", None), ("NA", "2", None), ("1", "", None)]:
            with self.subTest(hit=hit, miss=miss):
                path.write_text(header + f"0,cube0,{hit},{miss}\n")
                self.run_cli("--soc", "Ascend910B3", "--kernel", "test", "--freq-ghz", 1.8, "--output", self.out)
                self.assertEqual(json.loads(self.out.read_bytes())["onChipPmu"].get("l2CacheHitRatePct"), rate)
                self.out.unlink()

    def test_clock_inference_checks_all_available_tables(self):
        header = "block_id,sub_block_id,aic_total_cycles,aic_time(us)\n"
        (self.root / "Memory.csv").write_text(header + "0,cube0,1800,1\n")
        other = self.root / "PipeUtilization.csv"
        other.write_text(header + "0,cube0,2000,1\n")
        options = ("--soc", "Ascend910B3", "--kernel", "test", "--output", self.out)
        self.assertIn("--freq-ghz", self.run_cli(*options, success=False).stderr)
        self.run_cli(*options, "--freq-ghz", 2)
        self.assertEqual(json.loads(self.out.read_bytes())["freqGHz"], 2)
        self.out.unlink()
        other.write_text(header + "0,cube0,3600,2\n")
        self.run_cli(*options)
        self.assertEqual(json.loads(self.out.read_bytes())["freqGHz"], 1.8)

    def test_partial_compiler_dump_with_memory_plan_only(self):
        (self.root / "core0.veccore0.instr_log.dump").write_text("[info] [100] (PC: 0x10) VEC : (Binary: 0x1) VADD")
        dump = self.root / "compilerDump.json"
        options = ("--soc", "Ascend910B3", "--kernel", "test", "--freq-ghz", 1.8, "--output", self.out)
        dump.write_text('{"memoryPlan":[]}')
        self.run_cli(*options)
        parsed = json.loads(self.out.read_bytes())["compilerDump"]
        self.assertEqual((parsed["irTextLines"], parsed["pcToIrMap"]), ([], []))
        dump.write_text('{"irTextLines":{}}')
        self.assertIn("expected array", self.run_cli(*options, success=False).stderr)

    def test_collector_finalizes_native_intervals_only(self):
        # The vendor's output keeps per-core JSON separate from dumps and the all-core JSON.
        profile = self.root / "sim" / "OPPROF_sim"
        native = profile / "simulator" / "core0.veccore0"
        native.mkdir(parents=True)
        dump = profile / "dump"
        dump.mkdir()
        (dump / "core0.veccore0.instr_log.dump").write_text(
            "[info] [100] (PC: 0x10) VEC : (Binary: 0x1) VADD")
        (native.parent / "trace.json").write_text('{"traceEvents":[]}')
        board = self.root / "device" / "OPPROF_device"
        board.mkdir(parents=True)
        (board / "OpBasicInfo.csv").write_text("Op Name,Current Freq\nvec,1800\n")
        (board / "PipeUtilization.csv").write_text("block_id,sub_block_id,aiv_vec_ratio\n0,vector0,0.2\n")
        cmd = [sys.executable, str(ROOT / "tools/collect_capture.py"), "--finalize-only",
               "--output", str(self.root), "--kernel", "vec", "--soc", "Ascend910B3"]
        def finalize():
            return subprocess.run(cmd, capture_output=True, text=True, cwd=self.root)
        self.assertNotEqual(finalize().returncode, 0)
        self.assertFalse(self.out.exists())
        (native / "trace.json").write_text(json.dumps({"traceEvents": [
            {"ph": "M", "pid": 1, "name": "process_name", "args": {"name": "VECTOR"}},
            {"ph": "X", "pid": 1, "name": "VADD", "ts": 1, "dur": 0.25, "args": {"pc_addr": "0x10"}},
        ]}))
        (self.root / "sim.log").write_text("core0.veccore0 0.25 0.25\ncore0.veccore1 1.5 1.5\n")
        self.assertIn("Missing interval traces", finalize().stderr)
        self.assertFalse(self.out.exists())
        (self.root / "sim.log").write_text("core0.veccore0 0.25 0.25\n")
        result = finalize()
        self.assertEqual(result.returncode, 0, result.stderr)
        bundle = json.loads(self.out.read_text(encoding="utf-8"))
        [event] = bundle["simTrace"]
        self.assertEqual((event["coreId"], event["endCycle"]), ("AIV-0", 450))
        self.assertNotIn("timestampOnly", event)

    def test_batch_finalization_retries_only_incomplete_stages(self):
        stages = [dict(id=tag, kernel=tag) for tag in ("prefix", "combine")]
        manifest = self.root / "stages.json"
        manifest.write_text(json.dumps(dict(stages=stages)))
        for stage in stages:
            root = self.root / "capture" / stage["id"]
            trace = root / "sim" / "OPPROF_a" / "simulator" / "core0.veccore1"
            board = root / "device" / "OPPROF_b"
            trace.mkdir(parents=True)
            board.mkdir(parents=True)
            (trace / "trace.json").write_text(json.dumps(dict(traceEvents=[
                dict(ph="M", pid=2, name="process_name", args=dict(name="MTE2")),
                dict(ph="X", pid=2, name="COPY", ts=1, dur=0.2,
                     args=dict(pc_addr="0x40", process_bytes=12, detail="Src:OUT,Dst:UB,XN:X1=0x200,XD:X2=32")),
            ])))
            (board / "OpBasicInfo.csv").write_text(f"Op Name,Current Freq\n{stage['kernel']},1800\n")
        table = "block_id,sub_block_id,aiv_mte2_ratio\n0,vector1,0.3\n"
        (self.root / "capture/prefix/device/OPPROF_b/PipeUtilization.csv").write_text(table)
        cmd = [sys.executable, str(ROOT / "tools/collect_capture.py"), "--finalize-only", "--soc", "Ascend910B3",
               "--stages", str(manifest), "--output", str(self.root)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        first = self.root / "capture/prefix/profile.json"
        self.assertFalse((self.root / "profile.json").exists())
        original = first.stat().st_mtime_ns
        profile = json.loads(first.read_text(encoding="utf-8"))
        self.assertEqual(profile["compilerDump"]["memoryPlan"][0]["bufId"], "UB1/0x20+12")
        (self.root / "capture/combine/device/OPPROF_b/PipeUtilization.csv").write_text(table)
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(first.stat().st_mtime_ns, original)
        combined = json.loads((self.root / "profile.json").read_text(encoding="utf-8"))
        self.assertEqual([stage["id"] for stage in combined["stages"]], ["prefix", "combine"])
        for stage in combined["stages"]:
            path = self.root / "capture" / stage["id"] / "profile.json"
            self.assertEqual(stage["profile"], json.loads(path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
