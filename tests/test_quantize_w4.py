"""CPU-only checks for the optional W4 converter."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import quantize_w4 as w4


class W4ConverterTest(unittest.TestCase):
    def test_signed_codes_and_rounding(self):
        x = torch.tensor([[-7, 7, -1, 1, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5]], dtype=torch.bfloat16)
        data, scales = w4.quantize(x)
        self.assertEqual(data.dtype, torch.uint8)
        self.assertEqual(data.tolist(), [[0x79, 0x1f, 0, 0xe2, 0xe2]])
        self.assertEqual(scales.tolist(), [[1.0]])

    def test_groups_and_odd_row_boundary(self):
        x = torch.zeros((2, 33), dtype=torch.bfloat16)
        x[0, 31] = -14
        x[0, 32] = 28
        x[1, 32] = -7
        data, scales = w4.quantize(x)
        self.assertTrue(data.is_contiguous())
        self.assertEqual(data.tolist(), [[0] * 15 + [0x90, 7], [0] * 16 + [9]])
        self.assertEqual(scales.dtype, torch.float32)
        self.assertEqual(scales.tolist(), [[2.0, 4.0], [1.0, 1.0]])

    def test_tail_lengths(self):
        for k in (1, 2, 31, 32, 33, 63, 64, 65, 127, 1024, 3072):
            with self.subTest(k=k):
                x = ((torch.arange(3 * k) * 41 % 67) - 33).view(3, k).bfloat16()
                packed, scales = w4.quantize(x)
                self.assertEqual(packed.shape, (3, (k + 1) // 2))
                self.assertEqual(scales.shape, (3, (k + 31) // 32))
                for row in range(3):
                    raw = packed[row].tolist()
                    values = x[row].float().tolist()
                    for j in range(k):
                        nibble = (raw[j // 2] >> (4 * (j % 2))) & 15
                        self.assertNotEqual(nibble, 8)
                        q = nibble if nibble < 8 else nibble - 16
                        s = scales[row, j // 32].item()
                        self.assertLessEqual(abs(values[j] - q * s), 0.50001 * s)
                    if k % 2:
                        self.assertLess(raw[-1], 16)

    def test_ls3_scale_and_tail(self):
        x = torch.zeros((2, 33), dtype=torch.bfloat16)
        x[0, 0], x[0, 1], x[0, 32] = 7, 6.5, -14
        packed, scales = w4.quantize(x, ls3=True)
        # [7, 6] stays fixed; s = (49 + 39) / (49 + 36).
        self.assertEqual(packed.tolist(), [[0x67] + [0] * 15 + [9], [0] * 17])
        self.assertTrue(torch.equal(scales, torch.tensor([[88 / 85, 2.], [1., 1.]])))
        self.assertNotEqual(w4.LS3_FORMAT, w4.FORMAT)
        with self.assertRaises(ValueError):
            w4.quantize(torch.full((1, 32), torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16), ls3=True)

    def test_rejections(self):
        for value in (float('nan'), float('inf'), -float('inf')):
            with self.assertRaises(ValueError):
                w4.quantize(torch.tensor([[value]], dtype=torch.bfloat16))
        with self.assertRaises(FileExistsError):
            w4.convert(Path('unused'), Path(__file__))


if __name__ == '__main__':
    unittest.main()
