#!/usr/bin/env python3
"""Compare cold/hot BF16 prefix workloads against the per-row graph."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys

from batch_decode import case_name, digest, eligible, gpu_state, require, save_json


CASES = [(n, length) for length in (129, 513, 2016) for n in (1, 2, 4, 8)]
COUNTS = ('batch', 'length', 'pair', 'first', 'mode', 'hot', 'pool', 'cached', 'free', 'hits', 'reused',
          'prefill', 'decode', 'replay_batches', 'replay_rows', 'eager_rows', 'launches')
FIELDS = COUNTS + ('total_ms', 'output_tok_s', 'ttft_ms')


def decode_widths(n, suffix):
    # A sequence can consume at most one chunk or one decode token per poll.
    # Rows not visited when the budget runs out precede the just-served rows.
    ready = [(suffix, 31)] * n
    widths = []
    while ready:
        left, decoded, prefill = 256, 0, False
        served = []
        while left and ready:
            prompt, remaining = ready.pop(0)
            if prompt:
                prefill = True
                used = min(left, prompt)
                prompt -= used
                left -= used
            else:
                decoded += 1
                remaining -= 1
                left -= 1
            if remaining:
                served.append((prompt, remaining))
        ready.extend(served)
        if not prefill:
            widths.append(decoded)
    return widths


def schedule(n, suffix):
    widths = decode_widths(n, suffix)
    return len(widths), sum(widths)


def validate(data, n, length, pairs, *, batched=False, batch_graph=False):
    require(not (batched and batch_graph), 'conflicting prefix modes')
    reader = csv.DictReader(data.splitlines())
    extra = ('graph_handles',) if batch_graph else ('physical_widths',) if batched else ()
    fields = FIELDS[:-1] + extra + ('ttft_ms',)
    handles = {}
    require(tuple(reader.fieldnames or ()) == fields, 'wrong prefix CSV schema')
    records = list(reader)
    require(len(records) == 4 * (pairs + 2), 'incomplete cold/hot pair')
    pool = n * ((length + 32 + 15) // 16)
    shared = (length - 1) // 16
    widths = [decode_widths(n, suffix) for suffix in (length, length - shared * 16)]
    expected = [(len(group), sum(group)) for group in widths]
    groups = {(mode, hot): [] for mode in (0, 1) for hot in (0, 1)}
    for i, row in enumerate(records):
        pair, first, hot = i // 4 - 2, (i // 4) % 2, i % 2
        mode = first ^ ((i // 2) % 2)
        batches, replayed = expected[hot] if mode or batch_graph else (0, 0)
        launches = replayed if mode else batches
        reuse = hot * n * shared * 16
        counts = (n, length, pair, first, mode, hot, pool, shared, pool - shared, hot * n, reuse,
                  n * length - reuse, 31 * n, batches, replayed, 31 * n - replayed, launches)
        require(None not in row and None not in row.values() and
                tuple(int(row[k]) for k in COUNTS) == counts, f'prefix work or order mismatch at row {i}')
        if batched:
            physical = '' if mode else ''.join(str(width) for width in widths[hot] if width >= 2)
            require(row['physical_widths'] == physical, f'physical decode schedule mismatch at row {i}')
        if batch_graph:
            # Generate the expected identity sequence from the independent
            # schedule. Both engines live throughout all cold and hot pairs.
            buckets = [1] * replayed if mode else [1 << (w - 1).bit_length() for w in widths[hot]]
            sequence = ''.join(handles.setdefault((mode, bucket), chr(65 + len(handles))) for bucket in buckets)
            require(row['graph_handles'] == sequence, f'wrong graph bucket or changed handle at row {i}')
        total = float(row['total_ms'])
        rate = float(row['output_tok_s'])
        first_times = [float(v) for v in row['ttft_ms'].split(';')]
        require(math.isfinite(total) and total > 0 and math.isfinite(rate) and rate > 0 and
                abs(total * rate - 32000 * n) < 0.1, 'bad total or output rate')
        require(len(first_times) == n and all(0 < t <= total for t in first_times), 'bad per-request TTFT')
        if hot:
            # All warm suffixes fit in the same 256-token batch.
            require(len(set(first_times)) == 1, 'inconsistent first-sample synchronization')
        if pair >= 0:
            groups[mode, hot].append((total, rate, first_times, launches))
    return groups


def summarize(name, groups, *, batched=False, batch_graph=False):
    labels = ('batch-eager', 'row-graph') if batched else ('eager', 'graph')
    if batch_graph:
        labels = ('batch-graph', 'row-graph')
    for (mode, hot), runs in groups.items():
        ttft = sorted(t for r in runs for t in r[2])
        def percentile(q):
            return ttft[math.ceil(len(ttft) * q) - 1]
        total, rate = (median(r[k] for r in runs) for k in (0, 1))
        print(name, labels[mode], ('cold', 'hot')[hot], len(runs), runs[0][3],
              *(f'{x:.6f}' for x in (total, rate, median(ttft), percentile(.95), percentile(.99))),
              sep=',', flush=True)


def run(args):
    out = args.output.resolve()
    require(Path('build').resolve() in out.parents and
            subprocess.run(['git', 'check-ignore', '-q', '--', str(out / 'manifest.json')]).returncode == 0,
            'use a Git-ignored output directory under build/ in the repository root')
    manifest_path = out / 'manifest.json'
    version = 'prefix-graph-v1' if args.batch_graph else 'prefix-batch-v1' if args.batched else 'prefix-v1'
    options = dict(batched=args.batched, batch_graph=args.batch_graph)
    if args.check:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    else:
        require(1 <= args.pairs <= 100, 'pairs must be 1..100')
        manifest = dict(version=version, pairs=args.pairs, binary=digest(args.binary),
                        driver=digest(Path(__file__)), common=digest(Path(__file__).with_name('batch_decode.py')),
                        model={f: digest(args.model / f) for f in ('model.safetensors', 'tokenizer.json', 'config.json')})
        out.mkdir(parents=True, exist_ok=True)
        if manifest_path.exists():
            require(json.loads(manifest_path.read_text(encoding='utf-8')) == manifest,
                    'measurement configuration changed; use a new directory')
        else:
            save_json(manifest_path, manifest)
    pairs = manifest['pairs']
    require(manifest['version'] == version and 1 <= pairs <= 100, 'invalid prefix manifest')
    pending = []
    print('case,mode,cache,pairs,launches_per_window,total_ms,output_tok_s,ttft_p50_ms,ttft_p95_ms,ttft_p99_ms')
    for n, length in CASES:
        name = case_name(n, length)
        if args.case and name not in args.case:
            continue
        path, info = out / (name + '.csv'), out / (name + '.json')
        require(path.exists() == info.exists(), f'partial measurement for {name}; inspect before reuse')
        if not path.exists() and not args.check:
            gpu = gpu_state()
            print(f'{name}: {gpu}', file=sys.stderr, flush=True)
            if eligible(gpu, n):
                cmd = [str(args.binary.resolve()), str(args.model), str(n), str(length), str(pairs)]
                data = subprocess.check_output(cmd, text=True)
                validate(data, n, length, pairs, **options)
                with path.open('x', encoding='utf-8', newline='') as f:
                    f.write(data)
                save_json(info, dict(case=name, gpu=gpu, sha256=digest(path), manifest=digest(manifest_path)))
        if not path.exists():
            pending.append(name)
            continue
        meta = json.loads(info.read_text(encoding='utf-8'))
        require(meta['case'] == name and meta['sha256'] == digest(path) and eligible(meta['gpu'], n)
                and meta['manifest'] == digest(manifest_path), f'invalid evidence for {name}')
        groups = validate(path.read_text(encoding='utf-8'), n, length, pairs, **options)
        summarize(name, groups, **options)
    if pending:
        print('deferred or missing:', ', '.join(pending), file=sys.stderr)
        return 3
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--binary', type=Path)
    parser.add_argument('--model', type=Path, default=Path('model/Qwen3-0.6B'))
    parser.add_argument('--pairs', type=int, default=8)
    parser.add_argument('--case', action='append', choices=[case_name(*c) for c in CASES])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--batched', action='store_true', help='check physical decode widths vs the row graph')
    mode.add_argument('--batch-graph', action='store_true', help='check whole-batch graph replay vs the row graph')
    parser.add_argument('--check', action='store_true', help='offline validation only')
    args = parser.parse_args()
    if not args.check and not args.binary:
        parser.error('--binary is required for measurement')
    try:
        sys.exit(run(args))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f'prefix benchmark failed: {error}')
