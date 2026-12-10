import tempfile
import unittest
from pathlib import Path

from tools.capture_memory_wave import read_memory_wave


class MemoryWaveTest(unittest.TestCase):
    def test_high_crosses_window_and_partial_last_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            vcd = Path(tmp) / "core0_wave.vcd"
            vcd.write_text(
                "$scope module l1 $end\n$var wire 1 a read_en $end\n"
                "$upscope $end\n$enddefinitions $end\n0a\n#2\n1a\n#6\n0a\n"
                "#7\n1a\n#10\n", encoding="ascii")
            wave = read_memory_wave(vcd, bin_cycles=4)
            self.assertEqual(wave["endCycle"], 10)
            self.assertEqual(wave["ports"], [{"name": "L1 读", "active": [2, 3, 2]}])
