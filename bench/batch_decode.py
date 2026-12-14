#!/usr/bin/env python3
"""Measure or independently validate paired pure decode workloads."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
from statistics import median
import sys


LENGTHS = ('6', '128', '512', '2016', 'mixed', 'vary')
# Run the two target cases first. B=1 mixed/vary duplicate the six-token case.
CASES = [(4, 'mixed'), (1, '128')]
CASES += [(n, h) for h in LENGTHS for n in (1, 2, 4, 8)
          if (n, h) not in CASES and not (n == 1 and h in ('mixed', 'vary'))]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def case_name(n, history):
    return f'b{n}-{history}'


def validate(data, n, history, pairs, *, projection=False, batch_graph=False, w8=False, w4=False):
    quantized = w8 or w4
    require(not (w4 and w8 or projection and (quantized or batch_graph)), 'conflicting decode modes')
    prefix = 'w4_ls3_' if w4 else 'w8_' if w8 else ''
    projection_field = prefix + 'projections'
    reader = csv.DictReader(data.splitlines())
    columns = ('batch', 'history', 'pair', 'first', 'mode', 'steps', 'rows', 'launches', 'gemms',
               'gemm_n1', 'max_n', 'heads')
    if batch_graph and quantized:
        columns += (prefix + 'captured',)
    elif projection or quantized:
        columns += (projection_field, 'head_rows')
    columns += ('kernels', 'd2d', 'd2d_bytes', 'allocs', 'syncs', 'submit_ms', 'wait_ms',
                'event_ms', 'wall_ms', 'tok_s')
    require(tuple(reader.fieldnames or ()) == columns, 'wrong decode CSV schema')
    records = list(reader)
    require(len(records) == 2 * (pairs + 2), 'incomplete sample count')
    widths = [t % n + 1 if history == 'vary' else n for t in range(16)]
    singles = widths.count(1)
    per_window = sum(widths)
    groups = [[], []]
    for index, r in enumerate(records):
        pair = index // 2 - 2
        mode = (pair + index % 2) % 2
        launches = per_window if mode else (16 if batch_graph else 0)
        expected = (n, pair, pair % 2, mode, 16, per_window, launches, 0, 1)
        keys = ('batch', 'pair', 'first', 'mode', 'steps', 'rows', 'launches', 'allocs', 'syncs')
        require(None not in r and None not in r.values() and r['history'] == history
                and tuple(int(r[k]) for k in keys) == expected,
                f'unexpected work, order or replay at record {index}')
        for k in ('submit_ms', 'wait_ms', 'event_ms', 'wall_ms', 'tok_s'):
            r[k] = float(r[k])
            require(math.isfinite(r[k]) and r[k] > 0, f'invalid {k}')
        require(abs(r['submit_ms'] + r['wait_ms'] - r['wall_ms']) < 1e-4, 'wall interval mismatch')
        require(abs(r['tok_s'] * r['wall_ms'] - 1000 * per_window) < 0.1, 'invalid throughput')
        gemms = 113 * per_window if not mode else 0
        shape = (gemms, gemms, 1 - mode, (1 - mode) * per_window)
        if batch_graph:
            shape = (0, 0, 0, 0)
            if quantized:
                expected_capture = 0 if mode else (n - 1).bit_length() * 196
                require(int(r[prefix + 'captured']) == expected_capture, 'wrong quantized graph capture count')
            require((int(r['kernels']), int(r['d2d']), int(r['d2d_bytes'])) ==
                    (16 + launches, per_window, per_window * 151936 * 4), 'wrong graph staging or outputs')
        elif projection or quantized:
            if not mode:
                single_gemms = 1 if quantized else 113
                shape = (16 + (single_gemms - 1) * singles, single_gemms * singles, max(widths), 16)
            require(int(r[projection_field]) == (1 - mode) * (16 - singles) * 196 and
                    int(r['head_rows']) == (1 - mode) * per_window, 'incorrect physical projection counts')
        require(tuple(int(r[k]) for k in ('gemms', 'gemm_n1', 'max_n', 'heads')) == shape,
                'projection shape drift')
        require(int(r['kernels']) >= 16 and int(r['d2d']) > 0 and int(r['d2d_bytes']) > 0,
                'missing runtime instrumentation')
        if pair >= 0:
            groups[mode].append(r)
    for group in groups:
        require(len(group) == pairs, 'unbalanced pairs')
    return groups


# Intervals partition one marked decode step. The host API time overlaps GPU
# work and is intentionally not a member of PARTS.
PROJECTIONS = ('qkv_us', 'o_proj_us', 'gate_up_us', 'down_us')
EAGER = PROJECTIONS + ('qk_rope_us', 'append_us', 'attention_us', 'add_norm_us', 'activation_us', 'head_us')
GRAPH = ('stage_us', 'graph_body_us', 'copy_out_us')
PARTS = EAGER + GRAPH + ('other_us', 'sample_us')
LAYERS = tuple(f'layer{i}_us' for i in range(28))
SPANS = ('plain_step_us', 'marked_step_us', 'plain_window_ms', 'marked_window_ms')
PROFILE_COLUMNS = SPANS + ('step_overhead_pct', 'window_overhead_pct', 'projection_us', 'projection_pct',
                          'projection_head_pct', 'host_graph_us') + PARTS


def validate_profile(data, n, history, pairs):
    reader = csv.DictReader(data.splitlines())
    counts = ('batch', 'pair', 'first', 'mode', 'detail_first', 'step', 'active', 'rows', 'launches', 'gemms')
    times = SPANS + PARTS + LAYERS + ('host_graph_us',)
    require(sorted(reader.fieldnames or []) == sorted(counts + ('history',) + times), 'profile CSV schema')
    records = list(reader)
    require(len(records) == 2 * (pairs + 2), 'incomplete profile pair')
    steps = [(t % n + 1 if history == 'vary' else n) for t in range(16)]
    rows = sum(steps)
    groups = [[], []]
    for index, r in enumerate(records):
        pair = index // 2 - 2
        mode = (pair + index % 2) % 2
        expected = (n, pair, pair % 2, mode, ((pair + 2) // 2 + mode) % 2, 8,
                    steps[7], rows, mode * rows, (1 - mode) * rows * 113)
        require(None not in r and None not in r.values() and r['history'] == history and
                tuple(int(r[k]) for k in counts) == expected, f'profile work or order at record {index}')
        for k in times:
            r[k] = float(r[k])
            require(math.isfinite(r[k]) and r[k] >= 0, f'invalid {k}')
        require(all(r[k] > 0 for k in SPANS + ('sample_us',)), 'empty profile span')
        total = r['marked_step_us']
        require(math.isclose(sum(r[k] for k in PARTS), total, abs_tol=0.02, rel_tol=1e-5),
                'profile intervals do not cover the step')
        layer_sum = sum(r[k] for k in LAYERS)
        if mode:
            require(not layer_sum and not any(r[k] for k in EAGER) and r['host_graph_us'] > 0
                    and r['graph_body_us'] > 0, 'graph attribution mismatch')
        else:
            require(not any(r[k] for k in GRAPH + ('host_graph_us',)) and all(r[k] > 0 for k in EAGER + LAYERS),
                    'missing eager stage or layer')
            # Embedding, residual and final normalization can also appear in other_us.
            attributed = sum(r[k] for k in EAGER) - r['head_us']
            require(attributed - 0.1 <= layer_sum <= attributed + r['other_us'] + 0.1, 'invalid layer totals')
        r['projection_us'] = sum(r[k] for k in PROJECTIONS)
        r['projection_pct'] = 100 * r['projection_us'] / total
        r['projection_head_pct'] = 100 * (r['projection_us'] + r['head_us']) / total
        r['step_overhead_pct'] = 100 * (total / r['plain_step_us'] - 1)
        r['window_overhead_pct'] = 100 * (r['marked_window_ms'] / r['plain_window_ms'] - 1)
        if pair >= 0:
            groups[mode].append(r)
    return groups


def gpu_state():
    exe = shutil.which('nvidia-smi') or '/usr/lib/wsl/lib/nvidia-smi'
    cmd = [exe, '-i', '0', '--query-gpu=memory.free,utilization.gpu,temperature.gpu',
           '--format=csv,noheader,nounits']
    free, util, temp = map(float, subprocess.check_output(cmd, text=True).strip().split(','))
    require(all(math.isfinite(x) for x in (free, util, temp)) and 0 <= util <= 100, 'GPU query')
    return dict(free_mib=free, utilization=util, temperature=temp)


def eligible(gpu, n):
    return gpu['free_mib'] >= (6100 if n == 8 else 5000) and gpu['utilization'] <= 15


def save_json(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def run(args):
    out = args.output.resolve()
    build = Path('build').resolve()
    require(build in out.parents, 'output must be a subdirectory of build/ in the project root')
    require(subprocess.run(['git', 'check-ignore', '-q', '--', str(out / 'manifest.json')]).returncode == 0,
            'output is not ignored by Git')
    chosen = CASES if not args.case else [c for c in CASES if case_name(*c) in args.case]
    def parse(data, n, history, pairs):
        if args.profile:
            return validate_profile(data, n, history, pairs)
        return validate(data, n, history, pairs, projection=args.projection, batch_graph=args.batch_graph,
                        w8=args.w8, w4=args.w4)
    candidate = 'bf16-batch-graph-v1' if args.batch_graph else 'bf16-projection-v1' if args.projection else None
    quant = 'w4-ls3' if args.w4 else 'w8' if args.w8 else None
    if quant:
        candidate = f'{quant}-batch-graph-v1' if args.batch_graph else f'{quant}-projection-v1'
    manifest_path = out / 'manifest.json'
    if args.check:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    else:
        require(1 <= args.pairs <= 100, 'pairs must be 1..100')
        manifest = {'version': 1, 'program': digest(args.binary), 'pairs': args.pairs,
                    'model': digest(args.weights if quant else args.model / 'model.safetensors'),
                    'driver': digest(Path(__file__))}
        if quant:
            manifest['config'] = digest(args.model / 'config.json')
        if args.profile:
            manifest['profile_step'] = 8
        if candidate:
            manifest['candidate'] = candidate
        out.mkdir(parents=True, exist_ok=True)
        if manifest_path.exists():
            require(json.loads(manifest_path.read_text(encoding='utf-8')) == manifest,
                    'inputs changed; use a new output directory')
        else:
            save_json(manifest_path, manifest)
    pairs = manifest['pairs']
    require(1 <= pairs <= 100 and manifest['version'] == 1, 'unsupported measurement manifest')
    require(manifest.get('profile_step') == (8 if args.profile else None) and
            manifest.get('candidate') == candidate,
            'wrong measurement mode')
    pending = []
    columns = PROFILE_COLUMNS if args.profile else ('wall_ms', 'submit_ms', 'wait_ms', 'event_ms', 'tok_s')
    print('case,mode,pairs,rows,launches,gemms', *columns, sep=',')
    for n, history in chosen:
        key = case_name(n, history)
        path, info = out / (key + '.csv'), out / (key + '.json')
        require(path.exists() == info.exists(), f'incomplete result for {key}; inspect before reuse')
        if not path.exists() and not args.check:
            gpu = gpu_state()
            print(f'{key}: {gpu}', file=sys.stderr, flush=True)
            if eligible(gpu, n):
                cmd = [str(args.binary.resolve()), str(args.model), str(n), history, str(pairs)]
                if quant:
                    cmd.append(str(args.weights.resolve()))
                data = subprocess.check_output(cmd, text=True)
                parse(data, n, history, pairs)
                with path.open('x', encoding='utf-8', newline='') as f:
                    f.write(data)
                save_json(info, dict(case=key, gpu=gpu, sha256=digest(path), manifest=digest(manifest_path)))
        if not path.exists():
            pending.append(key)
            continue
        meta = json.loads(info.read_text(encoding='utf-8'))
        require(meta['case'] == key and meta['sha256'] == digest(path) and eligible(meta['gpu'], n)
                and meta['manifest'] == digest(manifest_path), f'invalid evidence for {key}')
        groups = parse(path.read_text(encoding='utf-8'), n, history, pairs)
        for mode, group in enumerate(groups):
            values = [median(r[k] for r in group) for k in columns]
            labels = ('projection-eager', 'row-graph') if args.projection else ('eager', 'graph')
            if quant:
                kind = 'graph' if args.batch_graph else 'eager'
                labels = (f'{quant}-batch-{kind}', f'{quant}-row-graph')
            elif args.batch_graph:
                labels = ('batch-graph', 'row-graph')
            print(key, labels[mode], pairs, group[0]['rows'], group[0]['launches'], group[0]['gemms'],
                  *(f'{x:.6f}' for x in values), sep=',', flush=True)
    if pending:
        print('deferred or missing:', ', '.join(pending), file=sys.stderr)
        return 3
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new or matching ignored build/ directory')
    parser.add_argument('--binary', type=Path)
    parser.add_argument('--model', type=Path, default=Path('model/Qwen3-0.6B'))
    parser.add_argument('--pairs', type=int, default=8)
    parser.add_argument('--case', action='append', choices=[case_name(*c) for c in CASES])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--profile', action='store_true', help='use benchmark_batch_profile and report step 8')
    mode.add_argument('--projection', action='store_true', help='use benchmark_batch_projection vs row graph')
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument('--w8', action='store_true', help='W8 eager or --batch-graph vs W8 row graph')
    precision.add_argument('--w4', action='store_true', help='W4-LS3 eager or --batch-graph vs W4-LS3 row graph')
    parser.add_argument('--weights', type=Path, help='checkpoint for --w8 or --w4 measurement')
    mode.add_argument('--batch-graph', action='store_true', help='use benchmark_batch_graph vs row graph')
    parser.add_argument('--check', action='store_true', help='validate existing outputs without accessing the GPU')
    args = parser.parse_args()
    if (args.w8 or args.w4) and (args.profile or args.projection):
        parser.error('--profile and --projection are BF16-only')
    if args.weights and (args.check or not (args.w8 or args.w4)):
        parser.error('--weights is only used for quantized measurement')
    if (args.w8 or args.w4) and not args.check and not args.weights:
        parser.error('quantized measurement requires --weights')
    if not args.check and not args.binary:
        parser.error('--binary is required for measurement')
    try:
        sys.exit(run(args))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f'benchmark failed: {error}')
