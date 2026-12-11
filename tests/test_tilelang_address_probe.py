"""Exercise device-address probing without requiring a CANN installation."""
import array
import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from collect_tilelang_addresses import launch_gm_allocations, normalize_launch, probe_operands, read_addresses, replay, viewer_package
from tilelang_address_probe import make_program, site_list
from tilelang_probe_launch import pack_args
from tilelang_pto_pc import fixpipe_destinations
from tilelang_slot_alignment import infer_l1_slots, possible_visits, uniform_readback


def two_slot_writer():
    lines = [
        "func.func @rotate(%x: !pto.ptr<i8, gm>, %count: i32, %y: !pto.ptr<i8, gm>) attributes {pto.entry} {",
        "  pto.section.cube {",
        "    %lo = pto.constant 2 : index",
        "    %hi = pto.constant 6 : index",
        "    %step = pto.constant 2 : index",
        "    scf.for %outer = %lo to %hi step %step {",
        "      scf.for %inner = %lo to %hi step %step {",
        "        %offset = pto.index_cast %inner signed : index -> i64",
        "        %ptr = pto.castptr %offset : i64 -> !pto.ptr<i8, l1>",
        "        pto.mte_gm_l1_frac %x, %ptr, nd2nz",
        "      }", "    }", "  }", "}",
    ]
    op = dict(mem="L1", buffer="stage", direction="write", starts=[2, 4],
              baseBytes=0, sizeBytes=8, accessBytes=2)
    return dict(kernelName="rotate", compilerDump=dict(irTextLines=lines, operandAddresses={"AIC-0": {"10": [op]}}))


class AddressProbeTest(unittest.TestCase):
    def test_vf_sites_are_exported_in_the_replay_ir_without_a_baseline(self):
        scope = ["  pto.vecscope {", "    pto.vlds %v, %src", "    pto.vsts %dst, %v", "  }"]
        report = dict(baselineBinarySha256="old", mlirSha256="old-ir",
                      sites=[dict(scope=1, line=2, hits=8)], skipped=[dict(scope=5, line=7, reason="mask")])
        source = dict(compilerDump=dict(irTextLines=scope * 2), vfAccessCapture=report)
        replay = dict(compilerDump=dict(irTextLines=["// setup", *scope, "// DMA", *scope]),
                      captureSource=dict(baselineBinarySha256="old", cycleOrigin=12))
        result = viewer_package(source, replay)
        self.assertEqual(result["captureSource"], {"cycleOrigin": 12})
        self.assertNotIn("vfSource", result)
        self.assertEqual(result["vfAccessCapture"], dict(sites=[dict(scope=2, line=3, hits=8)],
                                                         skipped=[dict(scope=7, line=9, reason="mask")]))
        replay["compilerDump"]["irTextLines"][2] = "    pto.vlds %v, %other"
        with self.assertRaises(ValueError):
            viewer_package(source, replay)

    def test_slot_matching_permits_losses_and_does_not_order_overlapping_intervals(self):
        visits = [(15, i, address) for i, address in enumerate([2, 4, 6])]
        one = (0, 8, 15, {2, 4, 6})
        self.assertEqual(possible_visits([one, (3, 4, 15, {4})], visits), [{0, 2}, {1}])
        self.assertEqual(possible_visits([one, (9, 10, 15, {4})], visits), [{0}, {1}])
        self.assertIsNone(possible_visits([(0, 2, 15, {6}), (3, 4, 15, {2})], visits))
        self.assertIsNone(possible_visits([one, one], visits[:1]))

    def test_slot_matching_rejects_different_or_missing_blocks(self):
        sites = {10: dict(operands=[dict(buffer="x", starts=[2, 4])])}
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "addresses.csv"
            header = "ir_line,block,subblock,loop_indices,bank,buffer,direction,offset_bytes\n"
            block0 = "10,0,0,1,L1,x,write,2\n"
            for block1, expected in [("", {}), ("10,1,0,1,L1,x,write,4\n", {}),
                                     ("10,1,0,1,L1,x,write,2\n", {10: {1: 2}})]:
                csv_path.write_text(header + block0 + block1)
                self.assertEqual(uniform_readback(csv_path, sites, 2), expected)

    @unittest.skipUnless(os.getenv("TILELANG_TEST_CAPTURE_DIR"), "Requires TILELANG_TEST_CAPTURE_DIR")
    def test_shipped_l1_inference_reproduces_from_archived_probe_and_readback(self):
        root = Path(os.environ["TILELANG_TEST_CAPTURE_DIR"])
        run = root / "address-run"
        source = json.loads((root / "profile.json").read_bytes())
        profile = json.loads((run / "profile.json").read_bytes())
        coverage = json.loads((run / "coverage.json").read_bytes())
        recorded = {ev["seq"]: (ev.pop("operandAddresses"), ev.pop("memoryInference"), ev["memoryOperands"])
                    for ev in profile["simTrace"] if "operandAddresses" in ev}
        for ev in profile["simTrace"]:
            if ev["seq"] in recorded:
                ev["memoryOperands"] = dict(reads=[], writes=[])
        with tarfile.open(run / "evidence.tgz") as archive, tempfile.TemporaryDirectory() as tmp:
            launch = json.load(archive.extractfile("launch.json"))
            blocks = launch["abi"]["blocks"]
            lines, plans, original, _, size = make_program(source, source["compilerDump"]["irTextLines"],
                                                           [s for s in site_list(source) if s["mem"] != "L0C" or s["direction"] == "read"], blocks)
            self.assertEqual(lines, archive.extractfile("probe.mlir").read().decode().splitlines())
            self.assertEqual(coverage["binarySha256"], hashlib.sha256(archive.extractfile("probe.aibin").read()).hexdigest())
            tmp = Path(tmp)
            (tmp / "readback.bin").write_bytes(archive.extractfile("readback.bin").read())
            read_addresses(tmp, plans, size, blocks)
            self.assertEqual((tmp / "addresses.csv").read_text(), (run / "addresses.csv").read_text())
            args = source, profile, plans, original, tmp / "addresses.csv", blocks
            self.assertEqual(infer_l1_slots(*args, blocks - 1), {})
            counts = infer_l1_slots(*args, coverage["alignmentScope"]["cubeCoresLowerBound"])
        self.assertEqual(counts, {145: dict(inferredIntervals=2, narrowedIntervals=7)})
        self.assertEqual(recorded, {e["seq"]: ([{k:v for k,v in op.items() if k != "addressEvidence"} for op in e["operandAddresses"]], e["memoryInference"], e["memoryOperands"])
                                    for e in profile["simTrace"] if "operandAddresses" in e})

    def test_diagnostic_gm_load_uses_tir_when_original_trace_missed_the_site(self):
        src = two_slot_writer()
        src.update(simTrace=[], socVersion="Ascend950DT_9582")
        src["compilerDump"].update(memoryPlan=[], pcToIrMap=[], lineTableSource={"profiledBinarySha256": "a"*64})
        lines = src["compilerDump"]["irTextLines"]
        evidence = {10: {"kind": "mte_gm_l1_frac", "operands": [
            {"name": "input", "mode": 1}, {"name": "stage", "mode": 2}]}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "dump").mkdir()
            (root / "dump/aicore_binary.o").write_bytes(b"diagnostic")
            (root / "dump/pc_start_addr.txt").write_text("0x1000")
            (root / "OpBasicInfo.csv").write_text("Op Name,Current Freq\nrotate,1800\n")
            (root / "trace.json").write_text(json.dumps({"traceEvents": [
                dict(pid="core0.cubecore", ph="X", tid="MTE2", name="MOV_OUT_TO_L1_MULTI_ND2NZ",
                     ts=1, dur=2, args={"pc_addr": "0x1004"})]}))
            pc_map = dict(binarySha256=hashlib.sha256(b"diagnostic").hexdigest(), mlirSha256="test",
                          offsets={"aic": {"0x4": 10}})
            result, _ = replay(src, lines, [], {10: 10}, pc_map, [], root, "", 0, evidence=evidence)
            event, = result["simTrace"]
            self.assertEqual(event["gmOperandName"], "input")
            self.assertNotIn("gmAccess", event)

    def test_launch_gm_sizes_use_native_pointer_argument_order(self):
        source = two_slot_writer()
        layout = {"args": [{"bytes": 80}, {"value": 7}, {"bytes": 12, "output": True}]}
        row = {"kind": "mte_gm_l1_frac", "operands": [{"name": "stage", "mode": 2}, {"name": "input", "mode": 1}]}
        groups = launch_gm_allocations(source, layout, {10: row})
        inp, = groups["GM_A"]["allocations"]
        out, = groups["GM_Out"]["allocations"]
        self.assertEqual((inp["name"], inp["localBuffer"], inp["sizeKiB"] * 1024), ("input", "stage", 80))
        self.assertEqual((out["name"], out["launchArgument"], out["sizeKiB"] * 1024), ("%y", 2, 12))
        self.assertNotIn("baseAddress", inp)
        layout["args"][2]["alias"] = 0
        self.assertNotIn("GM_Out", launch_gm_allocations(source, layout, {10: row}))

    def test_shared_fixpipe_pc_needs_a_known_destination_on_every_path(self):
        assembly = """0000 <kernel_mix_aic>:
    0: 00000000 JUMPCI #16 <kernel_mix_aic+0x10>
    4: 00000000 MOVI X13, #0
    8: 00000000 MOVK X13, #2, #1
    c: 00000000 JUMPI #20 <kernel_mix_aic+0x14>
   10: 00000000 MOVI X13, #64
   14: 00000000 FIX_L0C_TO_UB.f32 [X13], [X14], X18, X9"""
        with patch("tilelang_pto_pc.run", return_value=assembly):
            self.assertEqual(fixpipe_destinations("device.o", "kernel"), {"0x14": [64, 131072]})
        with patch("tilelang_pto_pc.run", return_value=assembly.replace("MOVI X13, #64", "MOV X13, X7")):
            self.assertEqual(fixpipe_destinations("device.o", "kernel"), {})

    def test_nested_nonunit_loop_readback_and_fallback(self):
        src = two_slot_writer()
        out, plans, original, types, size = make_program(src, src["compilerDump"]["irTextLines"], site_list(src), 2)
        plan, = plans
        self.assertEqual(types, ["!pto.ptr<i8, gm>", "i32", "!pto.ptr<i8, gm>"])
        self.assertEqual(plan["loops"], [("%outer", 2, 2, 2), ("%inner", 2, 2, 2)])
        self.assertEqual(size, 8)
        self.assertEqual(list(plan["tagged"].values()), [[2], [4]])
        self.assertTrue(all(original[n] == 10 for n in [*plan["tagged"], plan["fallback"]]))
        self.assertIn("pto.cmpi eq %offset", "\n".join(out))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "readback.bin").write_bytes(array.array("q", [-1, 0, 2, 4, 4, 2, 4, 2]).tobytes())
            self.assertEqual(read_addresses(root, plans, size, 2), [{0: {(0,), (2,), (4,)}}])
            with (root / "addresses.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 7)
            self.assertEqual((rows[0]["loop_indices"], rows[0]["offset_bytes"]), ("2/4", "0"))
            (root / "readback.bin").write_bytes(array.array("q", [7] * size).tobytes())
            with self.assertRaisesRegex(ValueError, "Out-of-allocation"):
                read_addresses(root, plans, size, 2)
        spans = []
        probe_operands(spans, plan, None, 0)
        self.assertNotIn("starts", spans[0])  # The fallback invalidates the old static candidates.
        probe_operands(spans, plan, (2,), 0)
        self.assertEqual(spans[0]["starts"], [2])

    def test_runtime_offset_without_static_candidates_is_read_back_only(self):
        src = two_slot_writer()
        src["compilerDump"]["operandAddresses"]["AIC-0"]["10"][0].pop("starts")
        sites = site_list(src)
        self.assertEqual(len(sites), 1)
        lines, plans, _, _, size = make_program(src, src["compilerDump"]["irTextLines"], sites, 2)
        plan, = plans
        self.assertFalse(plan["tagged"])
        self.assertEqual(size, 8)
        self.assertIn("pto.mte_gm_l1_frac %x, %ptr", lines[plan["fallback"]-1])
        self.assertTrue(any('"pto.store"' in line and '%offset)' in line for line in lines))
        spans = []
        probe_operands(spans, plan, None, 0)
        self.assertNotIn("addressEvidence", spans[0])
        self.assertNotIn("starts", spans[0])

    def test_abi_validation_and_packing(self):
        types = ["!pto.ptr<i8, gm>", "i32", "!pto.ptr<i8, gm>"]
        args = [{"file": "input.bin"}, {"value": 19}, {"alias": 0, "offset": 4, "bytes": 2, "output": True}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "input.bin").write_bytes(bytes(8))
            layout = dict(blocks=3, args=args)
            normalize_launch(layout, types, root)
            self.assertEqual(args[0]["bytes"], 8)
            args[2]["offset"] = 7
            with self.assertRaisesRegex(ValueError, "alias"):
                normalize_launch(layout, types, root)
        self.assertEqual(pack_args([("Q", 11), ("i", 19), ("Q", 13)]), struct.pack("<Qi4xQ", 11, 19, 13))

    def test_reject_mismatched_trace_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp)
            (trace / "dump").mkdir()
            (trace / "dump/aicore_binary.o").write_bytes(b"other build")
            with self.assertRaisesRegex(ValueError, "different device ELFs"):
                replay({}, [], [], {}, {"binarySha256": "mismatch"}, [], trace, "", 0)

    @unittest.skipUnless(os.getenv("TILELANG_TEST_CAPTURE_DIR"), "Requires TILELANG_TEST_CAPTURE_DIR")
    def test_real_split_destinations_and_per_vector_lane_offsets(self):
        sample = Path(os.environ["TILELANG_TEST_CAPTURE_DIR"]) / "profile.json"
        src = json.loads(sample.read_text(encoding="utf-8"))
        _, plans, _, _, _ = make_program(src, src["compilerDump"]["irTextLines"], site_list(src), 32)
        self.assertEqual(len(plans), 10)
        cube = [p for p in plans if p["kind"] == "mad"]
        self.assertEqual(len(cube), 2)
        self.assertTrue(all(p["operands"][0]["mem"] == "L0C" and len(p["tagged"]) == 2 for p in cube))
        fix = next(p for p in plans if p["kind"] == "mte_l0c_ub")
        spans = []
        probe_operands(spans, fix, next(iter(fix["tagged"].values())), 0)
        self.assertEqual({o["mem"] for o in spans}, {"UB0", "UB1", "L0C"})
        vec = next(p for p in plans if p["kind"] == "mte_ub_l1")
        spans = []
        probe_operands(spans, vec, next(iter(vec["tagged"].values())), 1)
        self.assertEqual(spans[0]["mem"], "UB1")
