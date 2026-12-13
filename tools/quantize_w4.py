"""Convert local tied Qwen3 BF16 weights to signed, low-nibble-first W4A16."""
import argparse
from pathlib import Path

import torch

import quantize_w8 as common


GROUP = 32
FORMAT = 'w4a16-sym-k32-lo-f32-v1'
LS3_FORMAT = 'w4a16-sym-k32-lo-f32-ls3-v1'


def quantize(matrix, *, ls3=False):
    codes, scales = common.quantize_groups(matrix, GROUP, 7)
    if ls3:
        # Alternate least-squares scale fitting and nearest-even code selection.
        # Only original weights enter the fit. Padded zeroes add no mass.
        n, k = matrix.shape
        pad = (0, -k % GROUP)
        x = torch.nn.functional.pad(matrix.float(), pad).view(n, -1, GROUP)
        q = torch.nn.functional.pad(codes.float(), pad).view_as(x)
        for _ in range(3):
            norm = q.square().sum(-1)
            scales = torch.where(norm == 0, 1.0, (x * q).sum(-1) / norm.clamp_min(1))
            if not torch.isfinite(scales * 7).all() or (scales <= 0).any():
                raise ValueError('invalid fitted W4 scale')
            q = (x / scales.unsqueeze(-1)).round_().clamp_(-7, 7)
        codes = q.view(n, -1)[:, :k].to(torch.int8)
    # Restart packing at every row. The last high nibble is zero for odd K.
    nibble = codes.to(torch.uint8) & 15
    if codes.shape[1] % 2:
        nibble = torch.nn.functional.pad(nibble, (0, 1))
    return nibble[:, 0::2] | (nibble[:, 1::2] << 4), scales


def convert(model, output, *, ls3=False):
    common.convert(model, output, encode=lambda t: quantize(t, ls3=ls3),
                   format_name=LS3_FORMAT if ls3 else FORMAT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path, help='directory containing the original BF16 checkpoint')
    parser.add_argument('output', type=Path, help='new .safetensors path (never overwritten)')
    parser.add_argument('--ls3', action='store_true', help='fit K32 scales with three least-squares updates')
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    convert(args.model, args.output, ls3=args.ls3)
