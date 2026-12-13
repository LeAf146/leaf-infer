"""Offline, serial, token IDs in / token IDs out. Run from the project root."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns


MODEL = Path('model/Qwen3-0.6B')
SEEDS = {6: [9707, 13, 21018, 13, 21927, 13], 128: [9707, 13],
         512: [9707, 13], 2016: [9707, 13]}
CASES = [(length, budget) for length in SEEDS for budget in (1, 32)]
EOS = [151645, 151643]
LEAF_MODES = {'leaf': 'NAIVE', 'leaf-flash': 'FLASH'}
VLLM_MODES = ('vllm', 'vllm-auto')


def prompt(length):
    seed = SEEDS[length]
    return (seed * ((length + len(seed) - 1) // len(seed)))[:length]


def schedule():
    # Pass 0 warms each shape; each measured shape occupies each position once.
    for index in range(len(CASES) + 1):
        offset = max(0, index - 1)
        for length, budget in CASES[offset:] + CASES[:offset]:
            yield index, length, budget


def leaf(calls, executable, mode):
    lines = [str(len(calls))]
    for _, length, budget in calls:
        lines.append(' '.join(map(str, [length, budget, *prompt(length)])))
    command = [str(executable), str(MODEL)]
    if mode == 'FLASH':
        command.append('--flash')
    process = subprocess.run(command, text=True, check=True,
                             input='\n'.join(lines) + '\n', stdout=subprocess.PIPE)
    output = iter(process.stdout.splitlines())
    if next(output, None) != 'attention=' + mode:
        raise RuntimeError('wrong attention mode or outdated benchmark binary; rebuild benchmark_leaf_generate')
    for line in output:
        ns, *tokens = map(int, line.split())
        yield ns, tokens


def vllm_calls(calls, metadata):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['VLLM_NO_USAGE_STATS'] = '1'
    os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
    import torch
    import transformers
    import vllm

    options = dict(dtype='bfloat16', tensor_parallel_size=1, max_model_len=2048,
                   max_num_seqs=1, max_num_batched_tokens=2048, enforce_eager=metadata['engine'] == 'vllm',
                   enable_prefix_caching=False, skip_tokenizer_init=True,
                   gpu_memory_utilization=0.55, generation_config='vllm', seed=0)
    metadata.update(vllm=vllm.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                    transformers=transformers.__version__, options=options)
    engine = vllm.LLM(model=str(MODEL.resolve()), **options)
    for _, length, budget in calls:
        ids = prompt(length)
        inputs = [{'prompt_token_ids': ids}]
        params = vllm.SamplingParams(temperature=0.0, max_tokens=budget, stop_token_ids=EOS,
                                     detokenize=False, ignore_eos=False)
        start = perf_counter_ns()
        output = engine.generate(inputs, params, use_tqdm=False)
        ns = perf_counter_ns() - start
        if len(output) != 1 or not output[0].finished or list(output[0].prompt_token_ids) != ids:
            raise RuntimeError('vLLM request or prompt IDs mismatch')
        yield ns, list(output[0].outputs[0].token_ids)


def verify(rows):
    for row, case in zip(rows, schedule(), strict=True):
        if (row['pass'], row['input'], row['budget']) != case or row['ns'] <= 0:
            raise ValueError('inconsistent sample metadata')
        out = row['tokens']
        if not out or len(out) > row['budget'] or any(t < 0 or t >= 151936 for t in out):
            raise ValueError('invalid generated token list')
        if any(t in EOS for t in out[:-1]) or (len(out) < row['budget'] and out[-1] not in EOS):
            raise ValueError('inconsistent stop reason')


def summarize(directory, baseline, peer):
    if baseline == peer:
        raise ValueError('choose two different engines')
    data = []
    for name in (baseline, peer):
        with (directory / (name + '.json')).open(encoding='utf-8') as f:
            item = json.load(f)
        if item['engine'] != name:
            raise ValueError('wrong engine in results')
        if item['prompts'] != {str(n): prompt(n) for n in SEEDS} or item['eos'] != EOS:
            raise ValueError('unexpected prompt or stop tokens')
        if name in VLLM_MODES and item['options']['enforce_eager'] != (name == 'vllm'):
            raise ValueError('unexpected vLLM execution mode')
        expected = {'dtype': 'bfloat16', 'max_model_len': 2048, 'max_num_seqs': 1,
                    'max_num_batched_tokens': 2048}
        if name in LEAF_MODES:
            expected.update(attention=LEAF_MODES[name], kv='Contiguous', chunked_prefill=False)
        else:
            expected.update(enable_prefix_caching=False, skip_tokenizer_init=True, tensor_parallel_size=1)
        if not expected.items() <= item['options'].items():
            raise ValueError('incompatible engine options')
        verify(item['samples'])
        data.append(item)
    for key in ('model_sha256', 'config_sha256', 'prompts', 'eos'):
        if data[0][key] != data[1][key]:
            raise ValueError('different ' + key)
    records = []
    one_token_ms = {}
    print(f'# comparing {baseline} with {peer}')
    print('input,budget,leaf_ms,peer_ms,leaf_over_peer,leaf_out_s,peer_out_s,exact_pairs,first_diff,leaf_lengths,peer_lengths')
    for length, budget in CASES:
        groups = [[r for r in item['samples'] if r['pass'] and (r['input'], r['budget']) == (length, budget)]
                  for item in data]
        lat = [median(r['ns'] for r in group) / 1e6 for group in groups]
        lengths = [sorted({len(r['tokens']) for r in group}) for group in groups]
        rate = [median(len(r['tokens']) * 1e9 / r['ns'] for r in group) for group in groups]
        matches, diffs = 0, []
        for a, b in zip(*groups, strict=True):
            if a['tokens'] == b['tokens']:
                matches += 1
            else:
                n = min(len(a['tokens']), len(b['tokens']))
                diffs.append(next((i for i in range(n) if a['tokens'][i] != b['tokens'][i]), n) + 1)
        ratio = f'{lat[0] / lat[1]:.3f}' if lengths == [[budget], [budget]] else 'NA'
        if budget == 1:
            one_token_ms[length] = lat
        record = dict(baseline=baseline, peer=peer, input_tokens=length, budget=budget, trials=len(groups[0]),
                      exact_pairs=matches, first_diff_1based=min(diffs, default=''), leaf_over_peer=ratio)
        for i, label in enumerate(('leaf', 'peer')):
            elapsed = [r['ns'] / 1e6 for r in groups[i]]
            record[label + '_lengths'] = ';'.join(map(str, lengths[i]))
            record[label + '_median_ms'] = round(lat[i], 6)
            record[label + '_min_ms'] = round(min(elapsed), 6)
            record[label + '_max_ms'] = round(max(elapsed), 6)
            record[label + '_out_tok_s'] = round(rate[i], 3)
            # Separate synchronized calls: this is not a measured inter-token interval.
            record[label + '_extra_ms_est'] = (round((lat[i] - one_token_ms[length][i]) / (budget - 1), 5)
                                               if budget > 1 and ratio != 'NA' else '')
        records.append(record)
        print(f'{length},{budget},{lat[0]:.3f},{lat[1]:.3f},{ratio},{rate[0]:.2f},{rate[1]:.2f},'
              f'{matches}/{len(groups[0])},{min(diffs, default="-")},{lengths[0]},{lengths[1]}')
        for item, group in zip(data, groups, strict=True):
            times = [r['ns'] / 1e6 for r in group]
            print(f"# {item['engine']} range_ms={min(times):.3f}..{max(times):.3f} "
                  f"unique_outputs={len({tuple(r['tokens']) for r in group})} ids={group[0]['tokens']}")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', choices=[*LEAF_MODES, *VLLM_MODES, 'summary'])
    parser.add_argument('directory', type=Path)
    parser.add_argument('--baseline', choices=LEAF_MODES, default='leaf', help='leaf path for a single comparison')
    parser.add_argument('--peer', choices=['leaf-flash', *VLLM_MODES], default='vllm', help='result to compare')
    parser.add_argument('--csv', type=Path, help='summary only: export all comparisons to a new CSV')
    parser.add_argument('--leaf-binary', type=Path, default=Path('build/wsl-cli/benchmark_leaf_generate'))
    args = parser.parse_args()
    if args.engine == 'summary':
        if args.csv:
            pairs = [('leaf', peer) for peer in VLLM_MODES]
            if (args.directory / 'leaf-flash.json').is_file():
                pairs.append(('leaf', 'leaf-flash'))
                pairs.extend(('leaf-flash', peer) for peer in VLLM_MODES)
            records = [row for left, right in pairs for row in summarize(args.directory, left, right)]
            with args.csv.open('x', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
                writer.writeheader()
                writer.writerows(records)
        else:
            summarize(args.directory, args.baseline, args.peer)
        return
    if args.csv:
        parser.error('--csv requires summary')
    args.directory.mkdir(parents=True, exist_ok=True)
    destination = args.directory / (args.engine + '.json')
    if destination.exists():
        parser.error(f'result already exists: {destination}; select a new directory')
    meta = dict(engine=args.engine, python=sys.version.split()[0], eos=EOS,
                prompts={n: prompt(n) for n in SEEDS}, samples=[])
    for name, key in [('model.safetensors', 'model_sha256'), ('config.json', 'config_sha256')]:
        with (MODEL / name).open('rb') as f:
            meta[key] = hashlib.file_digest(f, 'sha256').hexdigest()
    calls = list(schedule())
    if args.engine in LEAF_MODES:
        mode = LEAF_MODES[args.engine]
        meta['options'] = dict(dtype='bfloat16', attention=mode, kv='Contiguous', max_num_seqs=1,
                               max_model_len=2048, max_num_batched_tokens=2048, chunked_prefill=False)
        results = leaf(calls, args.leaf_binary, mode)
    else:
        results = vllm_calls(calls, meta)
    for (index, length, budget), (ns, tokens) in zip(calls, results, strict=True):
        meta['samples'].append({'pass': index, 'input': length, 'budget': budget, 'ns': ns, 'tokens': tokens})
    verify(meta['samples'])
    with destination.open('x', encoding='utf-8') as f:
        json.dump(meta, f, separators=(',', ':'))
        f.write('\n')
    print(f"{len(calls)} calls -> {destination}")
    for length, budget in CASES:
        rows = [r for r in meta['samples'] if r['pass'] and (r['input'], r['budget']) == (length, budget)]
        print(length, budget, median(r['ns'] for r in rows) / 1e6, 'ms, first run:', rows[0]['tokens'])


if __name__ == '__main__':
    main()
