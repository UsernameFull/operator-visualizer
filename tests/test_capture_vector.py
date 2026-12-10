import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from capture_vector import contiguous_widths


class VectorOperandTests(unittest.TestCase):
    def test_a3_packed_compare_ignores_the_previous_vector_mask(self):
        for mask in ([16, 0], [5, 0], [None, None]):
            widths = contiguous_widths("VCMPV", "Dtype:S32", {"XT": 0x400080800010101}, False, mask)
            self.assertEqual(widths["XD"], 32)
        self.assertEqual(contiguous_widths("VCMPVS", "Dtype:F16", {"XT": 0x100080000010001}, None, [None,None])["XD"], 16)

    def test_vcopy_has_a_count_per_repeat_and_vsel_uses_a_total_count(self):
        self.assertEqual(contiguous_widths("VCOPY", "Dtype:B16", {"XT": 0x800000100010001}, True, [16, 0]),
                         {"XN": 32, "XD": 256})
        self.assertEqual(contiguous_widths("VCOPY", "Dtype:B32", {"XT": 0x800010200000001}, True, [16, 0]),
                         {"XN": 256, "XD": 512})
        self.assertEqual(contiguous_widths("VSEL", "Dtype:F32", {"XT": 0x2080808010101}, True, [128, 0]), {"XD": 512})
        self.assertEqual(contiguous_widths("VSEL", "Dtype:F32", {"XT": 0x2080808010101}, None, [128, 0]), {})

    def test_conversion_uses_count_and_each_operand_type(self):
        regs = {"XD": 0, "XN": 64, "XT": 0x100080400010001}
        self.assertEqual(contiguous_widths("VCONV", "Conv_type:F32_F16R", regs, True, [2048, 0]),
                         {"XD": 4096, "XN": 8192})
        self.assertEqual(contiguous_widths("VCONV", "Conv_type:F32_F16R", regs, False, [5, 0]), {})
        self.assertEqual(contiguous_widths("VCONV", "Conv_type:F32_F16R", regs, None, [2048, 0]), {})

    def test_broadcast_and_interior_copy(self):
        self.assertEqual(contiguous_widths("VBRCB", "Dtype:B32", {"XT": 0x400000800000001}, None, [None, None]),
                         {"XN": 128, "XD": 1024})
        self.assertEqual(contiguous_widths("MOV_UB_TO_UB", "", {"XM": 0x100010}, None, []),
                         {"XD": 512, "XN": 512})
        self.assertEqual(contiguous_widths("MOV_UB_TO_UB", "", {"XM": 0x100100020}, None, []), {})
