"""Check source and address bindings against the published 950DT capture."""
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from export_tilelang_source import read_plan
from tilelang_pto_spans import map_marked_mlir, prepare_marked_dsl


class TileLangPtoTest(unittest.TestCase):
    @unittest.skipUnless(os.getenv("TILELANG_TEST_CAPTURE_DIR"), "Requires TILELANG_TEST_CAPTURE_DIR")
    def test_native_kernel_and_rotating_k_slots(self):
        profile = Path(os.environ["TILELANG_TEST_CAPTURE_DIR"]) / "profile.json"
        bundle = json.loads(profile.read_text(encoding="utf-8"))
        compiler = bundle["compilerDump"]
        self.assertEqual(compiler["codeKind"], "mlir")
        self.assertIn('pto.target_arch = "a5"', compiler["irTextLines"][0])
        src = compiler["kernelSource"]
        k_copy, = [row for row in compiler["pcToIrMap"]
                   if src["irToSource"].get(str(row["irLine"])) == 86]
        self.assertIn("pto.mte_gm_l1_frac", compiler["irTextLines"][k_copy["irLine"] - 1])
        self.assertIn("T.copy(K[", src["lines"][85])
        self.assertEqual(src["irToSource"]["1888"], 130)
        self.assertIn("pto.vexpdif", compiler["irTextLines"][1887])
        self.assertFalse(any(row["irLine"] == 1888 for row in compiler["pcToIrMap"]))
        candidates, = compiler["operandAddresses"]["AIC-0"][str(k_copy["irLine"])]
        self.assertEqual(candidates["starts"], [0, 32768, 65536])
        events = [ev for ev in bundle["simTrace"] if ev["pc"] == k_copy["pc"]]
        self.assertTrue(events)
        self.assertTrue(all(not ev["memoryOperands"]["writes"] for ev in events))
        plan = {p["bufId"]: (p["offsetKiB"], p["sizeKiB"]) for p in compiler["memoryPlan"]}
        self.assertEqual(plan["L1/Q_shared"], (192, 32))
        self.assertEqual(plan["UB0/O_ub"], plan["UB1/O_ub"])

    def test_statement_markers_verify_both_programs_and_boundaries(self):
        start, end = "viewer_before_0", "viewer_after_0"
        marked_dsl = f'pto.mem_bar("{start}")\npto.foo()\npto.mem_bar("{end}")\n'
        _, labels = prepare_marked_dsl(marked_dsl, "pto.foo()\n")
        with self.assertRaisesRegex(ValueError, "PTODSL"):
            prepare_marked_dsl(marked_dsl, "pto.bar()\n")
        def marker(label):
            return f'  pto.mem_bar "VST_VST" {{viewer.span = "{label}"}}\n'
        original = "pto.init_core\n  pto.foo\n  pto.bar\n"
        marked = "pto.init_core\n" + marker(start) + "  pto.foo\n  pto.bar\n" + marker(end)
        positions = [("core.py", 130)]
        self.assertEqual(map_marked_mlir(marked, original, labels, positions), {2: positions[0], 3: positions[0]})
        with self.assertRaisesRegex(ValueError, "changed the original MLIR"):
            map_marked_mlir(marked, original.replace("foo", "bar"), labels, positions)
        with self.assertRaisesRegex(ValueError, "markers differ"):
            map_marked_mlir(marked.replace(marker(end), ""), original, labels, positions)
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            map_marked_mlir(marked.replace(marker(start), marker(end)), original, labels, positions)

    def test_reject_plan_outside_bank(self):
        log = "Merged Buffer Name: buf_dyn_l0a\nBuffer: mat (Type: float32), Start Offset: 65536, Size: 4 bytes"
        with self.assertRaisesRegex(ValueError, "allocation"):
            read_plan(log, {"L0A": 64})
