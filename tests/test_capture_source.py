import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.capture_source import _ir_locations, _python_map, _resolve_data_symbol, _trace_pcs, add_helper_sources, load_source_map


class CaptureSourceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.export = self.root / "sim" / "OPPROF_one"
        self.trace_dir = self.export / "simulator"
        self.trace_dir.mkdir(parents=True)
        self.dump = self.export / "dump"
        self.dump.mkdir()
        self.elf = self.dump / "aicore_binary.o"
        self.elf.write_bytes(b"\x7fELF build A")
        self.base = self.dump / "pc_start_addr.txt"
        self.base.write_text("0x1000\n")
        self.map_path = self.root / "source-map.json"
        self.table = {
            "kernel": "my_kernel", "irFileName": "kernel.mlir", "irTextLines": ["  add"],
            "locations": {"AIV-0": {"0X01004": 1}},
            "tritonSource": {"fileName": "foo.py", "lines": ["x + y"], "irToSource": {"1": 1}},
            "source": {"loadAddress": "0x1000", "profiledBinarySha256": hashlib.sha256(self.elf.read_bytes()).hexdigest()},
        }
        self.rec = dict(coreId="AIV-0", pc="0x1004", pipe="Vector", mnemonic="VADD")

    def load(self, directory=None, records=None, kernel="my_kernel"):
        self.map_path.write_text(json.dumps(self.table))
        return load_source_map(self.map_path, directory or self.trace_dir,
                               [self.rec] if records is None else records, kernel)

    def test_observed_binding_and_flat_or_nested_capture(self):
        records = [self.rec, self.rec, {**self.rec, "pc": "0x1008"}]
        for directory in (self.root, self.root / "sim", self.export, self.trace_dir, self.dump):
            self.assertEqual(self.load(directory, records)["pcToIrMap"], [dict(
                coreId="AIV-0", pc="0x1004", irLine=1, pipe="Vector", opSymbol="VADD", opText="add",
            )])
        self.assertEqual(self.load()["memoryPlan"], [])

    def test_rejects_wrong_kernel_base_and_full_elf(self):
        with self.assertRaisesRegex(ValueError, "kernel mismatch"):
            self.load(kernel="other")
        self.base.write_text("0x2000")
        with self.assertRaisesRegex(ValueError, "PC base mismatch"):
            self.load()
        self.base.write_text("0x1000")
        self.elf.write_bytes(self.elf.read_bytes() + b"changed non-code bytes")
        with self.assertRaisesRegex(ValueError, "ELF SHA-256 mismatch"):
            self.load()

    def test_rejects_out_of_range_even_if_not_observed(self):
        self.table["locations"]["AIV-0"]["0x1010"] = 2
        with self.assertRaisesRegex(ValueError, "IR .*out of range"):
            self.load()
        del self.table["locations"]["AIV-0"]["0x1010"]
        self.table["tritonSource"]["irToSource"]["1"] = 2
        with self.assertRaisesRegex(ValueError, "Triton source line out of range"):
            self.load()

    def test_rejects_ambiguous_pc_trace_and_duplicate_json_key(self):
        with self.assertRaisesRegex(ValueError, "Ambiguous instruction"):
            self.load(records=[self.rec, {**self.rec, "mnemonic": "VMUL"}])
        self.table["locations"]["AIV-0"]["0x1004"] = 1
        with self.assertRaisesRegex(ValueError, "Ambiguous PC spelling"):
            self.load()
        self.map_path.write_text('{"kernel":"my_kernel","kernel":"my_kernel"}')
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            load_source_map(self.map_path, self.trace_dir, [self.rec], "my_kernel")

    def test_nonzero_core_group_and_source_snapshot(self):
        lane = self.trace_dir / "core7.veccore0"
        lane.mkdir()
        (lane / "trace.json").write_text('{"traceEvents":[{"ph":"X","args":{"pc_addr":"0x1004"}}]}')
        self.assertEqual(_trace_pcs(self.trace_dir, 7), {"AIV-0": {0x1004}})
        with self.assertRaisesRegex(ValueError, "No instruction PCs for core group 0"):
            _trace_pcs(self.trace_dir, 0)

        source = self.root / "foo.py"
        source.write_bytes(b"def k():\n    pass\n")
        source_path = "/build/foo.py"
        plain = ["func.func @k(%arg0: i32) {", "  return", "}"]
        debug = [f'#loc = loc("{source_path}":1:0)', f'#loc2 = loc("{source_path}":2:4)',
                 "func.func @k(%x: i32 loc(#loc)) {", "  return loc(#loc2)", "} loc(#loc)"]
        frames, entry_sources = _ir_locations(plain, debug, 1)
        args = SimpleNamespace(source=source, source_debug_path=source_path,
                               source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertEqual(_python_map(args, frames, entry_sources)[0]["irToSource"], {2: 2, 3: 1})
        source.write_bytes(b"def k():\n    return\n")
        with self.assertRaisesRegex(ValueError, "source SHA-256 mismatch"):
            _python_map(args, frames, entry_sources)

    def test_helper_only_locations_use_the_compiled_revision(self):
        repo = self.root / "repo"
        repo.mkdir()
        def git(*args):
            return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
        git("init", "-q")
        (repo / "kernel.py").write_bytes(b"def kernel(): pass\n")
        (repo / "helper.py").write_bytes(b"def helper():\n    return 2\n")
        git("add", ".")
        git("-c", "user.name=test", "-c", "user.email=test@localhost", "-c", "commit.gpgsign=false",
            "commit", "-qm", "fixture")
        revision = git("rev-parse", "HEAD")
        (repo / "helper.py").write_bytes(b"other version\n")
        primary = dict(sourcePath="/build/kernel.py", lines=["def kernel(): pass"], irToSource={1: 1})
        frames = {2: [("/build/helper.py", 2, 1)], 3: [("/elsewhere/helper.py", 1, 1)]}
        add_helper_sources(primary, frames, repo, revision, "/build")
        [helper] = primary["relatedFiles"]
        self.assertEqual((helper["fileName"], helper["irToSource"], helper["lines"][1]),
                         ("helper.py", {2: 2}, "    return 2"))

    def test_structural_region_location_and_callsite(self):
        plain = ['func.func @k(%arg: i32) {', '  scf.if %c {', '  } else {',
                 '    %r = linalg.reduce ins(%v : tensor<2xf32>) outs(%o : tensor<f32>) dimensions = [0] ',
                 '      (%in: f32, %init: f32) {', '        linalg.yield %in : f32',
                 '      }', '  }', '}']
        debug = plain.copy()
        debug[0] = debug[0].replace('i32)', 'i32 loc(#loc))')
        debug[4] = debug[4].replace('f32,', 'f32 loc(#loc),')
        debug[6] += ' loc(#loc3)'
        debug[7] += ' loc(#loc4)'
        debug[8] += ' loc(#loc)'
        debug += ['#loc = loc("/build/k.py":1:0)', '#loc1 = loc("/triton/standard.py":302:36)',
                  '#loc2 = loc("/build/k.py":2:4)', '#loc3 = loc(callsite(#loc1 at #loc2))',
                  '#loc4 = loc("/build/k.py":3:4)']
        frames, entry_sources = _ir_locations(plain, debug, 1)
        self.assertNotIn(1, frames)  # declaration is not a body location
        self.assertEqual(frames[2], [("/build/k.py", 3, 4)])
        self.assertNotIn(3, frames)  # transition, not a distinct operation
        self.assertNotIn(5, frames)  # block argument, not an operation
        self.assertEqual(frames[4], frames[7])
        source = self.root / 'k.py'
        source.write_bytes(b'def k():\n    sum(x)\n    pass\n')
        result, _ = _python_map(SimpleNamespace(source=source, source_debug_path='/build/k.py',
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()), frames, entry_sources)
        self.assertEqual(result['irToSource'][4], 2)
        self.assertEqual(result['irToCallsite'][4], [dict(file='/triton/standard.py', line=302, column=36)])
        self.assertNotIn(2, result['irToCallsite'])

    def test_data_marker_requires_independent_owner_and_line(self):
        site = dict(FunctionName='$d.7', FileName='/tmp/kernel.mlir', StartFileName='/tmp/kernel.mlir', StartLine=3, Line=39)
        args = (self.elf, 0x14, site, 'k', '/tmp/kernel.mlir', 3)
        with patch('tools.capture_source._tool', return_value='0x0014\nhelper\n/tmp/kernel.mlir:39\nk\n/tmp/kernel.mlir:39\n'):
            self.assertEqual(_resolve_data_symbol(*args), 39)
        with patch('tools.capture_source._tool', return_value='0x0014\nk\n/tmp/kernel.mlir:40\n'):
            self.assertIsNone(_resolve_data_symbol(*args))
