#!/usr/bin/env python3
"""Compare tokenized finite and online engines on the same decode schedule."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys

from batch_decode import case_name, digest, eligible, gpu_state, require, save_json


CASES = [(4, 'mixed'), (4, 'vary'), (1, '128'), (2, 'mixed'), (8, 'mixed'),
         (1, '6'), (1, '512'), (1, '2016'), (4, '128'), (4, '2016')]
FIELDS = ('format', 'batch', 'history', 'api', 'pair', 'mode', 'polls', 'tokens', 'buckets',
          'replay_batches', 'replay_rows', 'eager_rows', 'launches', 'allocations',
          'total_ms', 'arrivals_ms', 'done_ms', 'samples')
METRICS = ('ttft', 'tpot', 'e2e')


def schedule(n, history, online, grouped=False):
    """Reconstruct FIFO chunk rotation independently of the SDK wrappers."""
    varying = history == 'vary'
    late = online and varying
    if varying:
        require(n == 4, 'vary requires four slots')
        prompt, budgets = [6, 128, 6, 512], [16, 14, 12, 8]
    else:
        prompt = [[6, 128, 512, 2016][i % 4] if history == 'mixed' else int(history) for i in range(n)]
        budgets = [16] * n
    remaining = budgets.copy()
    ready = list(range(n - int(late)))
    polls, mixed = 0, 0
    events = []
    while ready:
        if late and polls == 2:
            ready.append(n - 1)
        polls += 1
        left, decoded, prefill = 256, 0, False
        served, samples = [], []
        while left and ready:
            i = ready.pop(0)
            if prompt[i]:
                prefill = True
                length = min(left, prompt[i])
                left -= length
                prompt[i] -= length
            else:
                decoded += 1
                left -= 1
            if not prompt[i]:
                samples.append(i)
                remaining[i] -= 1
            if remaining[i]:
                served.append(i)
        ready.extend(served)
        group = grouped and prefill and decoded >= 2 and n <= 8
        if prefill and not group:
            mixed += decoded
        if samples:
            events.append((samples, decoded if group or not prefill else 0, group))
    require(not any(remaining), 'unfinished scheduling plan')
    return polls, budgets, mixed, events


def validate(data, fmt, n, history, pairs, *, compare_mixed=False):
    reader = csv.DictReader(data.splitlines())
    fields = FIELDS[:15] + ('mixed_batches', 'mixed_rows') + FIELDS[15:] if compare_mixed else FIELDS
    require(tuple(reader.fieldnames or ()) == fields, 'unexpected engine CSV schema')
    records = list(reader)
    require(len(records) == 4 * (pairs + 2), 'incomplete engine samples')
    groups = {(api, mode): [] for api in ('finite', 'online') for mode in (0, 1)}
    plans = {(api, mode): schedule(n, history, api == 'online', compare_mixed and mode == 0)
             for api, mode in groups}
    for index, row in enumerate(records):
        require(None not in row and None not in row.values(), 'wrong number of columns')
        pair = index // 4 - 2
        mode = (pair + index % 2) % 2
        api = 'online' if index % 4 >= 2 else 'finite'
        polls, budgets, mixed, events = plans[api, mode]
        batches = sum(bool(size) for _, size, _ in events)
        replay = sum(size for _, size, _ in events)
        serial = mode == 1 and not compare_mixed
        calls = replay if serial else batches
        if compare_mixed:
            subgroups = [size for _, size, group in events if group]
            require((int(row['mixed_batches']), int(row['mixed_rows'])) == (len(subgroups), sum(subgroups)),
                    f'incorrect mixed subgroup accounting at record {index}')
        counts = (pair, mode, polls if api == 'online' else 0, sum(budgets),
                  2 if serial else 2 + (n - 1).bit_length(), batches, replay, mixed, calls, 0)
        require((row['format'], int(row['batch']), row['history'], row['api']) == (fmt, n, history, api)
                and tuple(int(row[k]) for k in FIELDS[4:14]) == counts,
                f'wrong effective work, order or graph counts at record {index}')
        total = float(row['total_ms'])
        start, done = ([float(v) for v in row[key].split(';')] for key in ('arrivals_ms', 'done_ms'))
        require(math.isfinite(total) and total > 0 and len(start) == len(done) == n and
                start == sorted(start) and all(0 <= x < y <= total for x, y in zip(start, done)),
                'invalid request boundaries')
        if api == 'finite':
            require(start == [0.] * n and done == [total] * n, 'finite results must be visible together')
        times = [[] for _ in budgets]
        raw_events = row['samples'].split(';')
        require(len(raw_events) == len(events), 'missing sampled step')
        previous = 0.
        for event, (ids, decoded, _) in zip(raw_events, events):
            time, width, launches = event.split(':')
            ms = float(time)
            require(previous < ms <= total and int(width) == len(ids) and
                    int(launches) == (decoded if serial else int(bool(decoded))), 'bad sample or per-step launches')
            for i in ids:
                require(start[i] < ms <= done[i], 'sample outside request lifetime')
                times[i].append(ms)
            previous = ms
        if api == 'online' and history == 'vary':
            require(times[0][1] <= start[-1] < times[0][2], 'late arrival outside its scheduled turn')
        initial = n - int(api == 'online' and history == 'vary')
        require(max(start[:initial]) < min(t[0] for t in times), 'initial submission after first sample')
        require([len(t) for t in times] == budgets, 'wrong per-request token counts')
        if api == 'online':
            for i in range(n):
                for j in range(i):
                    if times[i][-1] == times[j][-1]:
                        require(done[i] == done[j], 'different notifications for the same poll')
                    else:
                        early, last = sorted((i, j), key=lambda k: times[k][-1])
                        require(done[early] < times[last][-1], 'late or reordered completion')
        if pair >= 0:
            groups[api, mode].append(dict(total=total, rate=1000 * sum(budgets) / total,
                ttft=[t[0] - s for t, s in zip(times, start)],
                tpot=[(t[-1] - t[0]) / (len(t) - 1) for t in times],
                e2e=[y - x for x, y in zip(start, done)], calls=calls, mixed=mixed, tokens=sum(budgets)))
    return groups


def summarize(fmt, key, groups, *, compare_mixed=False):
    labels = ('grouped', 'fallback') if compare_mixed else ('batch-graph', 'row-graph')
    for (api, mode), runs in groups.items():
        values = [median(r[k] for r in runs) for k in ('total', 'rate')]
        for metric in METRICS:
            points = sorted(t for run in runs for t in run[metric])
            values.extend((median(points), points[math.ceil(.95 * len(points)) - 1],
                           points[math.ceil(.99 * len(points)) - 1]))
        print(fmt, key, api, labels[mode], len(runs), runs[0]['tokens'],
              runs[0]['calls'], runs[0]['mixed'], *(f'{v:.6f}' for v in values), sep=',', flush=True)


def run(args):
    out = args.output.resolve()
    manifest_path = out / 'manifest.json'
    require(Path('build').resolve() in out.parents and
            subprocess.run(['git', 'check-ignore', '-q', '--', str(manifest_path)]).returncode == 0,
            'use a Git-ignored directory under build/ in the repository root')
    fmt = 'w4-ls3' if args.w4 else 'w8' if args.w8 else 'bf16'
    version = 'engine-mixed-v1' if args.group_mixed else 'engine-v1'
    if args.check:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    else:
        require(1 <= args.pairs <= 100, 'pairs must be 1..100')
        manifest = dict(version=version, format=fmt, pairs=args.pairs, binary=digest(args.binary),
                        driver=digest(Path(__file__)), common=digest(Path(__file__).with_name('batch_decode.py')),
                        config=digest(args.model / 'config.json'),
                        model=digest(args.weights or args.model / 'model.safetensors'))
        if fmt == 'bf16':
            manifest['tokenizer'] = digest(args.model / 'tokenizer.json')
        out.mkdir(parents=True, exist_ok=True)
        if manifest_path.exists():
            require(json.loads(manifest_path.read_text(encoding='utf-8')) == manifest,
                    'engine inputs changed; use a new directory')
        else:
            save_json(manifest_path, manifest)
    pairs = manifest['pairs']
    require(manifest['version'] == version and manifest['format'] == fmt and 1 <= pairs <= 100,
            'wrong engine manifest')
    pending = []
    print('format,case,api,mode,pairs,tokens,launches,eager_rows,total_ms,output_tok_s',
          *(f'{metric}_p{q}_ms' for metric in METRICS for q in (50, 95, 99)), sep=',')
    for n, history in CASES:
        key = case_name(n, history)
        if args.case and key not in args.case:
            continue
        path, info = out / (key + '.csv'), out / (key + '.json')
        require(path.exists() == info.exists(), f'partial engine result {key}')
        if not args.check and not path.exists():
            gpu = gpu_state()
            print(f'{key}: {gpu}', file=sys.stderr, flush=True)
            if eligible(gpu, n):
                cmd = [str(args.binary.resolve()), str(args.model), str(n), history, str(pairs)]
                if args.weights:
                    cmd.extend(['--w4' if args.w4 else '--w8', str(args.weights.resolve())])
                if args.group_mixed:
                    cmd.append('--group-mixed')
                data = subprocess.check_output(cmd, text=True)
                validate(data, fmt, n, history, pairs, compare_mixed=args.group_mixed)
                with path.open('x', encoding='utf-8', newline='') as f:
                    f.write(data)
                save_json(info, dict(case=key, gpu=gpu, sha256=digest(path), manifest=digest(manifest_path)))
        if not path.exists():
            pending.append(key)
            continue
        meta = json.loads(info.read_text(encoding='utf-8'))
        require(meta['case'] == key and meta['sha256'] == digest(path) and eligible(meta['gpu'], n)
                and meta['manifest'] == digest(manifest_path), f'invalid evidence for {key}')
        groups = validate(path.read_text(encoding='utf-8'), fmt, n, history, pairs, compare_mixed=args.group_mixed)
        summarize(fmt, key, groups, compare_mixed=args.group_mixed)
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
    parser.add_argument('--case', action='append', choices=[case_name(*case) for case in CASES])
    fmt = parser.add_mutually_exclusive_group()
    fmt.add_argument('--w8', action='store_true')
    fmt.add_argument('--w4', action='store_true')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--group-mixed', action='store_true', help='compare mixed grouping with whole-batch fallback')
    parser.add_argument('--check', action='store_true', help='validate offline, no GPU access')
    args = parser.parse_args()
    if bool(args.weights) != (not args.check and (args.w8 or args.w4)):
        parser.error('supply --weights only for quantized measurements')
    if not args.check and not args.binary:
        parser.error('--binary required for measurement')
    try:
        sys.exit(run(args))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f'engine benchmark failed: {error}')
