"""Development-only W8 converter checks; no downloaded weights or GPU required."""
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import quantize_w8 as w8


class ConverterTest(unittest.TestCase):
    def test_ties_zero_and_tail(self):
        matrix = torch.zeros((2, 129), dtype=torch.bfloat16)
        matrix[0, :7] = torch.tensor([127, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5])
        matrix[0, 128] = -63.5
        matrix[1, 128] = 254
        codes, scales = w8.quantize(matrix)
        self.assertEqual(codes.dtype, torch.int8)
        self.assertEqual(scales.dtype, torch.float32)
        self.assertEqual(codes.shape, matrix.shape)
        self.assertTrue(codes.is_contiguous())
        self.assertEqual(scales.tolist(), [[1.0, 0.5], [1.0, 2.0]])
        self.assertEqual(codes[0, :7].tolist(), [127, 0, 2, 2, 0, -2, -2])
        self.assertEqual(codes[:, 128].tolist(), [-127, 127])
        self.assertFalse(codes[1, :128].any())

    def test_invalid_matrix(self):
        for bad in (torch.ones(1, 128), torch.zeros(1, dtype=torch.bfloat16),
                    torch.empty(3, 0, dtype=torch.bfloat16),
                    *(torch.tensor([[x]], dtype=torch.bfloat16) for x in (float('nan'), float('inf'), -float('inf')))):
            with self.subTest(shape=bad.shape, dtype=bad.dtype), self.assertRaises(ValueError):
                w8.quantize(bad)

    def test_existing_output_is_never_opened(self):
        with patch.object(Path, 'open', side_effect=AssertionError('opened an existing destination')):
            with self.assertRaises(FileExistsError):
                w8.convert(Path('no-such-model'), Path(__file__))

    def test_tied_model(self):
        # Exercise the file protocol in memory, including exact equality of a tied head.
        config = dict(model_type='qwen3', tie_word_embeddings=True, hidden_size=4,
                      intermediate_size=6, head_dim=4, num_attention_heads=2,
                      num_key_value_heads=1, vocab_size=8, num_hidden_layers=1)
        tensors = {name: torch.zeros(shape, dtype=torch.bfloat16)
                   for name, shape, _ in w8.layout(config)}
        tensors['lm_head.weight'] = tensors['model.embed_tokens.weight'].clone()
        result = io.BytesIO()
        with patch.object(Path, 'exists', return_value=False), \
             patch.object(Path, 'read_text', return_value=json.dumps(config)), \
             patch.object(w8, 'safe_open') as opened, patch.object(Path, 'open') as write:
            archive = opened.return_value.__enter__.return_value
            archive.keys.side_effect = tensors.keys
            archive.get_tensor.side_effect = tensors.__getitem__
            write.return_value.__enter__.return_value = result
            w8.convert(Path('model'), Path('output'))
            write.assert_called_once_with('xb')
            packed = load(result.getvalue())
            self.assertNotIn('lm_head.weight', packed)
            self.assertEqual(len(packed), 20)
            self.assertEqual(sum(x.dtype == torch.int8 for x in packed.values()), 7)
            self.assertEqual(sum(x.dtype == torch.float32 for x in packed.values()), 7)
            tensors['lm_head.weight'][0, 0] = -0.0
            with self.assertRaisesRegex(ValueError, 'tied embedding'):
                w8.convert(Path('model'), Path('output'))
            del tensors['lm_head.weight']
            tensors['unknown'] = torch.zeros(1)
            with self.assertRaisesRegex(ValueError, 'unexpected weights'):
                w8.convert(Path('model'), Path('output'))
            del tensors['model.norm.weight']
            with self.assertRaisesRegex(ValueError, 'missing weight'):
                w8.convert(Path('model'), Path('output'))
            write.assert_called_once_with('xb')


if __name__ == '__main__':
    unittest.main()
