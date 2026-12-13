"""Convert a local, tied Qwen3 BF16 archive to leaf W8A16. CPU only."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save


GROUP = 128
FORMAT = 'w8a16-sym-k128-f32-v1'


def quantize_groups(matrix, group, limit):
    """One symmetric FP32 scale per output row and group along K."""
    if matrix.ndim != 2 or min(matrix.shape) <= 0 or matrix.dtype != torch.bfloat16:
        raise ValueError('expected a nonempty BF16 matrix')
    n, k = matrix.shape
    padded = torch.nn.functional.pad(matrix.float(), (0, -k % group))
    groups = padded.view(n, -1, group)
    maxima = groups.abs().amax(dim=-1)
    scales = torch.where(maxima == 0, 1.0, maxima / limit)
    if not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError('unrepresentable scale or nonfinite input')
    # torch.round uses ties-to-even. Padding is not part of the stored codes.
    codes = (groups / scales.unsqueeze(-1)).round_().clamp_(-limit, limit).to(torch.int8)
    return codes.view(n, -1)[:, :k].contiguous(), scales


def quantize(matrix):
    return quantize_groups(matrix, GROUP, 127)


def layout(config):
    if config['model_type'] != 'qwen3' or config['tie_word_embeddings'] is not True:
        raise ValueError('expected tied Qwen3 weights')
    hidden, mid, dim = config['hidden_size'], config['intermediate_size'], config['head_dim']
    q = config['num_attention_heads'] * dim
    kv = config['num_key_value_heads'] * dim
    if min(hidden, mid, dim, q, kv, config['vocab_size'], config['num_hidden_layers']) <= 0 or q % kv:
        raise ValueError('invalid Qwen3 dimensions')
    yield 'model.embed_tokens.weight', (config['vocab_size'], hidden), False
    yield 'model.norm.weight', (hidden,), False
    for i in range(config['num_hidden_layers']):
        prefix = f'model.layers.{i}.'
        for name, size in [('input_layernorm', hidden), ('post_attention_layernorm', hidden),
                           ('self_attn.q_norm', dim), ('self_attn.k_norm', dim)]:
            yield prefix + name + '.weight', (size,), False
        for name, rows, cols in [('self_attn.q', q, hidden), ('self_attn.k', kv, hidden),
                                 ('self_attn.v', kv, hidden), ('self_attn.o', hidden, q),
                                 ('mlp.gate', mid, hidden), ('mlp.up', mid, hidden),
                                 ('mlp.down', hidden, mid)]:
            yield prefix + name + '_proj.weight', (rows, cols), True


def convert(model, output, *, encode=quantize, format_name=FORMAT):
    if output.exists():
        raise FileExistsError(f'refusing to replace {output}')
    config = json.loads((model / 'config.json').read_text(encoding='utf-8'))
    tensors = {}
    originals = codes = 0
    with safe_open(model / 'model.safetensors', framework='pt', device='cpu') as archive:
        names = set(archive.keys())
        for name, shape, projection in layout(config):
            if name not in names:
                raise ValueError(f'missing weight: {name}')
            names.remove(name)
            t = archive.get_tensor(name)
            if t.dtype != torch.bfloat16 or tuple(t.shape) != shape:
                raise ValueError(f'wrong shape or dtype: {name}')
            originals += t.numel() * 2
            if projection:
                tensors[name], tensors[name + '.scale'] = encode(t)
                codes += t.numel()
            else:
                if not torch.isfinite(t).all():
                    raise ValueError(f'nonfinite weight: {name}')
                tensors[name] = t
        if 'lm_head.weight' in names:
            names.remove('lm_head.weight')
            head = archive.get_tensor('lm_head.weight')
            embed = tensors['model.embed_tokens.weight']
            if head.dtype != embed.dtype or not torch.equal(head.view(torch.int16), embed.view(torch.int16)):
                raise ValueError('lm_head.weight differs from tied embedding')
        if names:
            raise ValueError(f'unexpected weights: {sorted(names)}')
        payload = save(tensors, metadata={'leaf_quant': format_name})
    # Serialize and validate before creating the destination; never modify the source.
    with output.open('xb') as f:
        f.write(payload)
    print(f'format={format_name} unique_bf16_bytes={originals} codes={codes} tensors={len(tensors)}')
    print(f'file_bytes={len(payload)} sha256={hashlib.sha256(payload).hexdigest()}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path, help='local directory with config.json and model.safetensors')
    parser.add_argument('output', type=Path, help='new .safetensors path (existing files are refused)')
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    convert(args.model, args.output)
