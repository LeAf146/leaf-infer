"""BF16 tokenized finite batches: leaf batch graphs versus vLLM 0.11 V1.

Run from the project root. Raw results and logs belong under ignored build/.
The measured unit is a synchronous finite request set, not pure decode or streaming TTFT.
"""
import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns, sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from batch_decode import digest, eligible, gpu_state, require, save_json

MODEL = Path('model/Qwen3-0.6B')
EOS = [151645, 151643]
MODES = ('leaf-dense', 'leaf-paged', 'vllm-eager', 'vllm-auto')
CASES = [(n, h, k) for n in (1, 2, 4, 8) for h in ('6', '128', '512', '2016', 'mixed') for k in (1, 32)]
MODEL_SHA = 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
CONFIG_SHA = '660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd'


def key(case):
    n, history, budget = case
    return f'b{n}-{history}-o{budget}'


def prompts(case):
    n, history, _ = case
    lengths = [int(history)] * n if history != 'mixed' else [6, 128, 512, 2016] * 2
    result = []
    for length in lengths[:n]:
        seed = [9707, 13, 21018, 13, 21927, 13] if length == 6 else [9707, 13]
        result.append((seed * ((length + len(seed) - 1) // len(seed)))[:length])
    return result


def verify(record, case, trials):
    require(record['case'] == key(case) and record['prompts'] == prompts(case), 'wrong workload')
    require(len(record['samples']) == trials + 2, 'incomplete samples')
    n, _, budget = case
    for i, row in enumerate(record['samples']):
        require(row['trial'] == i - 2 and type(row['ns']) is int and row['ns'] > 0, 'invalid timing/order')
        require(len(row['tokens']) == n, 'wrong output batch size')
        for ids in row['tokens']:
            require(0 < len(ids) <= budget and all(type(t) is int and 0 <= t < 151936 for t in ids), 'invalid IDs')
            require(not any(t in EOS for t in ids[:-1]) and (len(ids) == budget or ids[-1] in EOS), 'invalid stop')
        if 'replay_rows' in row:
            decode = sum(len(ids) - 1 for ids in row['tokens'])
            require(row['replay_rows'] + row['eager_rows'] == decode and
                    0 <= row['replay_batches'] <= row['replay_rows'], 'wrong decode accounting')


@contextlib.contextmanager
def leaf_engine(args):
    mode = args.mode.removeprefix('leaf-')
    proc = subprocess.Popen([str(args.binary.resolve()), str(MODEL), mode, str(args.batch_tokens)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    try:
        require(proc.stdout.readline().strip() == 'ready ' + mode, 'leaf startup failed')
        def generate(case):
            inputs = prompts(case)
            payload = [str(len(inputs))]
            for ids in inputs:
                payload.append(' '.join(map(str, [len(ids), case[2], *ids])))
            proc.stdin.write('\n'.join(payload) + '\n')
            proc.stdin.flush()
            parts = list(map(int, proc.stdout.readline().split()))
            require(len(parts) >= 4, 'missing leaf result')
            ns, batches, rows, eager = parts[:4]
            cursor, outputs = 4, []
            for _ in inputs:
                length = parts[cursor]
                cursor += 1
                outputs.append(parts[cursor:cursor + length])
                cursor += length
            require(cursor == len(parts), 'invalid leaf protocol')
            return dict(ns=ns, tokens=outputs, replay_batches=batches, replay_rows=rows, eager_rows=eager)
        yield generate, dict(binary=digest(args.binary), execution='batch-graph',
                             kv=mode, group_mixed_decode=False)
        proc.stdin.close()
        require(proc.wait(timeout=30) == 0 and not proc.stdout.read(), 'leaf failed at shutdown')
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()
        if not proc.stdin.closed:
            proc.stdin.close()


@contextlib.contextmanager
def vllm_engine(args):
    os.environ.update(HF_HUB_OFFLINE='1', VLLM_NO_USAGE_STATS='1', VLLM_WORKER_MULTIPROC_METHOD='spawn')
    import torch
    import transformers
    import vllm
    options = dict(dtype='bfloat16', tensor_parallel_size=1, max_model_len=2048, max_num_seqs=8,
                   max_num_batched_tokens=args.batch_tokens, enable_chunked_prefill=True,
                   enforce_eager=args.mode == 'vllm-eager', enable_prefix_caching=False,
                   skip_tokenizer_init=True, gpu_memory_utilization=0.55, generation_config='vllm', seed=0)
    engine = vllm.LLM(model=str(MODEL.resolve()), **options)
    def generate(case):
        inputs = [{'prompt_token_ids': ids} for ids in prompts(case)]
        params = vllm.SamplingParams(temperature=0, max_tokens=case[2], stop_token_ids=EOS,
                                     ignore_eos=False, detokenize=False)
        begin = perf_counter_ns()
        outputs = engine.generate(inputs, params, use_tqdm=False)
        ns = perf_counter_ns() - begin
        require(len(outputs) == case[0] and all(r.finished for r in outputs), 'vLLM incomplete output')
        require([list(r.prompt_token_ids) for r in outputs] == prompts(case), 'vLLM order or input changed')
        return dict(ns=ns, tokens=[list(r.outputs[0].token_ids) for r in outputs])
    yield generate, dict(vllm=vllm.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                         transformers=transformers.__version__, options=options)


def read_manifest(out):
    result = json.loads((out / 'workload.json').read_text())
    require(result['model'] == MODEL_SHA and result['config'] == CONFIG_SHA and result['version'] == 1,
            'wrong checkpoint or manifest')
    require(result['eos'] == EOS and 1 <= result['trials'] <= 100 and
            result['batch_tokens'] in (256, 512, 2048), 'invalid run settings')
    return result


def measure(args):
    out = args.output.resolve()
    require(Path('build').resolve() in out.parents and
            subprocess.run(['git', 'check-ignore', '-q', '--', str(out / 'workload.json')]).returncode == 0,
            'output must be ignored under build/')
    require(digest(MODEL / 'model.safetensors') == MODEL_SHA and digest(MODEL / 'config.json') == CONFIG_SHA,
            'model changed')
    workload = dict(version=1, model=MODEL_SHA, config=CONFIG_SHA, eos=EOS, trials=args.trials,
                    batch_tokens=args.batch_tokens, driver=digest(Path(__file__)))
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'workload.json'
    if path.exists():
        require(json.loads(path.read_text()) == workload, 'inputs changed; use a fresh directory')
    else:
        save_json(path, workload)
    chosen = [case for case in CASES if not args.case or key(case) in args.case]
    todo = [case for case in chosen if not (out / f'{args.mode}-{key(case)}.json').exists()]
    if not todo:
        print('all requested results already exist')
        return 0
    gpu = gpu_state()
    print('preflight', gpu, flush=True)
    if not eligible(gpu, 8):
        print('deferred: GPU gate requires >=6100 MiB free and <=15% utilization', flush=True)
        return 3
    binding = leaf_engine if args.mode.startswith('leaf-') else vllm_engine
    with binding(args) as (generate, meta):
        meta.update(mode=args.mode, gpu=gpu, python=sys.version.split()[0], manifest=digest(path))
        deferred = []
        for case in todo:
            # Let this process's preceding shape drain before querying external
            # activity. Loaded engines retain memory, so use the original free
            # memory admission plus idle utilization here, not free VRAM again.
            sleep(1.1)
            idle = gpu_state()
            print('shape_preflight', args.mode, key(case), idle, flush=True)
            if idle['utilization'] > 15:
                deferred.append(key(case))
                continue
            record = dict(meta, case=key(case), prompts=prompts(case), shape_gpu=idle, samples=[])
            for trial in range(-2, args.trials):
                row = generate(case)
                row['trial'] = trial
                record['samples'].append(row)
            verify(record, case, args.trials)
            save_json(out / f'{args.mode}-{key(case)}.json', record)
            runs = record['samples'][2:]
            print(args.mode, key(case), 'median_ms', median(r['ns'] for r in runs) / 1e6,
                  'output_lengths', [len(t) for t in runs[0]['tokens']], flush=True)
    if deferred:
        print('deferred shapes:', ', '.join(deferred), flush=True)
        return 3
    return 0


def quantile(values, q):
    return sorted(values)[math.ceil(len(values) * q) - 1]


def summary(args):
    out = args.output
    version = read_manifest(out)
    records = []
    for case in CASES:
        if args.case and key(case) not in args.case:
            continue
        runs = {}
        for mode in MODES:
            path = out / f'{mode}-{key(case)}.json'
            if not path.exists():
                continue
            data = json.loads(path.read_text())
            require(data['mode'] == mode and data['manifest'] == digest(out / 'workload.json'), 'result identity changed')
            require(eligible(data['gpu'], 8), 'invalid initial GPU gate')
            if 'shape_gpu' in data:
                require(0 <= data['shape_gpu']['utilization'] <= 15, 'invalid shape GPU gate')
            verify(data, case, version['trials'])
            if mode.startswith('vllm'):
                opts = data['options']
                expected = dict(enforce_eager=mode == 'vllm-eager', max_num_seqs=8,
                                max_num_batched_tokens=version['batch_tokens'], enable_prefix_caching=False,
                                dtype='bfloat16', max_model_len=2048, tensor_parallel_size=1,
                                enable_chunked_prefill=True, skip_tokenizer_init=True,
                                gpu_memory_utilization=0.55, generation_config='vllm', seed=0)
                require(expected.items() <= opts.items(), 'incompatible vLLM options')
            else:
                require(data['execution'] == 'batch-graph' and data['kv'] == mode.removeprefix('leaf-') and
                        not data['group_mixed_decode'], 'incompatible leaf options')
            runs[mode] = data['samples'][2:]
        for mode, samples in runs.items():
            times = [r['ns'] / 1e6 for r in samples]
            tokens = [sum(map(len, r['tokens'])) for r in samples]
            rate = median(k * 1e9 / r['ns'] for k, r in zip(tokens, samples, strict=True))
            row = dict(case=key(case), mode=mode, trials=len(samples), min_output=min(tokens), max_output=max(tokens),
                       median_ms=median(times), p95_ms=quantile(times, .95), p99_ms=quantile(times, .99),
                       min_ms=min(times), max_ms=max(times), output_tok_s=rate,
                       exact_vs_leaf_dense='', first_diff_1based='', leaf_over_peer='')
            if 'leaf-dense' in runs:
                ref = runs['leaf-dense']
                diffs = []
                matches = 0
                for a, b in zip(ref, samples, strict=True):
                    for x, y in zip(a['tokens'], b['tokens'], strict=True):
                        matches += x == y
                        if x != y:
                            diffs.append(next((j + 1 for j in range(min(len(x), len(y))) if x[j] != y[j]), min(len(x), len(y)) + 1))
                row['exact_vs_leaf_dense'] = f'{matches}/{len(samples) * case[0]}'
                row['first_diff_1based'] = min(diffs, default='')
                if all(k == case[0] * case[2] for k in tokens) and all(sum(map(len, r['tokens'])) == case[0] * case[2] for r in ref):
                    row['leaf_over_peer'] = median(r['ns'] for r in ref) / median(r['ns'] for r in samples)
            records.append(row)
    require(records, 'no samples')
    if args.csv:
        with args.csv.open('x', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
    writer = csv.DictWriter(sys.stdout, fieldnames=records[0])
    writer.writeheader()
    writer.writerows(records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=(*MODES, 'summary'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--binary', type=Path)
    parser.add_argument('--trials', type=int, default=8)
    parser.add_argument('--batch-tokens', type=int, choices=(256, 512, 2048), default=256)
    parser.add_argument('--case', action='append', choices=[key(c) for c in CASES])
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    if args.mode.startswith('leaf-') and args.binary is None:
        parser.error('leaf measurements require --binary')
    try:
        if args.mode == 'summary':
            summary(args)
        else:
            sys.exit(measure(args))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f'batch comparison failed: {error}')
