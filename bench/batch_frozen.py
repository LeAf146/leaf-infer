#!/usr/bin/env python3
"""Pair the frozen D116 BF16 graph with the batch graph on the same device (Linux)."""
import argparse
import contextlib
import csv
import hashlib
import json
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys

from batch_decode import case_name, digest, eligible, gpu_state, require, save_json, validate


FROZEN = Path('build/batched-inference/baseline')
SOURCE = 'a56ecf0914442f4afb0e386bef4eff8d2a6566c2b936f8baab095216484a6169'
REFERENCES = '335b7792dbfede52fe0ec39992fe2ed219d49bbb25fec1c6f98475e8b273fc59'
MODEL = 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
CASES = [(4, 'mixed'), (1, '128'), (1, '6'), (1, '512'), (1, '2016'),
         (2, 'mixed'), (4, '2016'), (4, 'vary')]
SLOTS = (1, 2, 4, 8)
SIDES = ('batch', 'd116')
LIBS = ('execution_cuda', 'compute_cuda', 'execution_cpu', 'scheduling', 'state', 'compute_cpu', 'format', 'foundation')
HEADER = ('batch,history,pair,first,mode,steps,rows,launches,gemms,gemm_n1,max_n,heads,kernels,'
          'd2d,d2d_bytes,allocs,syncs,submit_ms,wait_ms,event_ms,wall_ms,tok_s')
VOCAB = 151936
CONTEXT = 2048
KV_TOKEN = 28 * 2 * 8 * 128 * 2
WORKSPACE = 2 * CONTEXT * 1024 * 2 + 1024 * 2 + CONTEXT * 16384 * 2
BLAS = 4 << 20


def frozen_tree():
    for name, folder, expected, count in (('manifest', 'source', SOURCE, 192),
                                          ('references', 'd116', REFERENCES, 47)):
        path = FROZEN / (name + '.csv')
        require(digest(path) == expected, f'changed D116 {name}')
        with path.open(encoding='utf-8-sig', newline='') as f:
            entries = list(csv.DictReader(f))
        require(len(entries) == count, f'incomplete D116 {name}')
        for entry in entries:
            item = FROZEN / folder / entry['Path']
            require(digest(item) == entry['SHA256'].lower(), f'changed D116 artifact: {item}')


def build(args, out):
    frozen_tree()
    model = digest(args.model / 'model.safetensors')
    require(model == MODEL, 'expected the frozen BF16 checkpoint')
    versions = dict(version=1, pairs=args.pairs, model=model, config=digest(args.model / 'config.json'),
                    source=SOURCE, references=REFERENCES, compiler=subprocess.check_output(
                        ['g++', '-dumpfullversion'], text=True).strip(), workers={},
                    benchmark={p: digest(Path('bench') / p) for p in
                               ('batch_decode.cpp', 'batch_resource.h', 'batch_decode_profile.h',
                                'batch_decode.py', 'batch_frozen.py')})
    for side in SIDES:
        old = side == 'd116'
        src = FROZEN / 'source/src' if old else Path('src')
        lib = FROZEN / 'd116/graph' if old else args.build
        archives = [lib / f'libleaf_{name}.a' for name in LIBS]
        compiler = ['g++', '-std=c++20', '-O3', '-DNDEBUG', '-Wall', '-Wextra', '-Wpedantic', '-Werror',
                    '-DLEAF_ENABLE_CUDA_GRAPH=1', '-DLEAF_BATCH_GRAPH=1', '-DLEAF_FROZEN_COMPARE=1',
                    '-isystem', str(args.cuda / 'include')]
        if old:
            compiler.append('-DLEAF_FROZEN_D116=1')
        compiler += [f'-I{src / name}' for name in ('foundation', 'format', 'compute', 'state', 'scheduling', 'execution')]
        compiler += [f'-Wl,--wrap={sym}' for sym in ('cudaGraphLaunch', 'cudaLaunchKernel', 'cudaMalloc', 'cudaFree',
                                                   'cudaMemcpyAsync', 'cudaStreamSynchronize', 'cublasGemmEx')]
        program = out / 'programs' / side
        compiler += ['bench/batch_decode.cpp', '-o', str(program), '-Wl,--start-group', *map(str, archives),
                     '-Wl,--end-group', f'-L{args.cuda / "lib64"}', f'-Wl,-rpath,{args.cuda / "lib64"}',
                     '-lcublas', '-lcudart', '-ldl', '-pthread']
        inputs = dict(command=compiler, libs={a.name: digest(a) for a in archives})
        if not (out / 'manifest.json').exists():
            require(not program.exists(), 'existing binary without manifest: choose a fresh output directory')
            program.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(compiler, check=True)
        inputs['sha256'] = digest(program)
        versions['workers'][side] = inputs
    require(versions['workers']['batch']['sha256'] != versions['workers']['d116']['sha256'], 'identical workers')
    return versions


def check_manifest(version, out):
    require((version['version'], version['model'], version['source'], version['references']) ==
            (1, MODEL, SOURCE, REFERENCES) and type(version['pairs']) is int and 1 <= version['pairs'] <= 100,
            'wrong manifest')
    workers = version['workers']
    require(set(workers) == set(SIDES) and workers['batch']['sha256'] != workers['d116']['sha256'],
            'missing or identical workers')
    # The checker may have been tightened since the run. Verify the binaries
    # and their recorded linkage without running a compiler or using the GPU.
    for side in SIDES:
        record = workers[side]
        flags = record['command']
        old = side == 'd116'
        names = [f'libleaf_{lib}.a' for lib in LIBS]
        paths = [Path(arg) for arg in flags if arg.endswith('.a')]
        require(digest(out / 'programs' / side) == record['sha256'] and
                ('-DLEAF_FROZEN_D116=1' in flags) == old and '-DLEAF_FROZEN_COMPARE=1' in flags and
                '-DLEAF_BATCH_GRAPH=1' in flags and '-O3' in flags and
                [p.name for p in paths] == names and set(record['libs']) == set(names),
                f'invalid worker identity or link inputs: {side}')
        if old:
            require(all(p.parent == FROZEN / 'd116/graph' for p in paths), 'wrong frozen library path')
        require(all(digest(p) == record['libs'][p.name] for p in paths), f'changed {side} libraries')


def checked_ready(data, mode, n, history):
    fields = data.split(',')
    require(len(fields) == 12 and fields[:4] == ['ready', str(mode), str(n), history], 'wrong worker or workload')
    buckets = 2 if mode else 2 + (n - 1).bit_length()
    require(int(fields[4]) == buckets and 0 < float(fields[5]) < 120000, 'wrong graph setup')
    weights, io, graph, initial, loaded, ready = map(int, fields[6:])
    expected_io = n * (CONTEXT * 4 + 17 * (4 + VOCAB * 4))
    require(weights == 1192099840 and io == expected_io and graph == n * CONTEXT * KV_TOKEN +
            WORKSPACE + BLAS + CONTEXT * 4 + VOCAB * 4 + 16, 'unexpected explicit allocation budget')
    require(initial >= 0 and loaded >= weights and ready >= weights + io + graph, 'invalid CUDA snapshot')
    return dict(buckets=buckets, setup_ms=float(fields[5]), weights=weights, io=io, graph=graph,
                snapshots=[initial, loaded, ready])


def timeout(*_):
    raise TimeoutError('worker timed out')


@contextlib.contextmanager
def worker(out, model, mode, n, history, pairs):
    cmd = [str(out / 'programs' / SIDES[mode]), str(model), str(n), history, str(pairs)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        signal.alarm(180)
        ready = proc.stdout.readline().decode('ascii').strip()
        checked_ready(ready, mode, n, history)
        signal.alarm(0)
        yield proc, ready
        proc.stdin.close()
        require(proc.wait(timeout=90) == 0 and not proc.stdout.read(1), 'worker failed or emitted unexpected bytes')
    finally:
        signal.alarm(0)
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()
        proc.stdin.close()


def command(proc, value):
    signal.alarm(180)
    proc.stdin.write(f'{value}\n'.encode('ascii'))
    proc.stdin.flush()
    line = proc.stdout.readline().decode('ascii').strip()
    require(line, 'worker returned no record')
    return line


def payload_size(n, history):
    outputs = n + (8 * (n + 1) if history == 'vary' else n * 16)
    return outputs * (VOCAB + 1) * 4


def paired(out, model, n, history, pairs):
    lines, hashes = [HEADER], []
    with contextlib.ExitStack() as stack:
        # Both contexts stay warm. Exactly one worker is allowed to submit;
        # the other blocks on its input pipe. Never co-reside two B8 pools.
        engines = [stack.enter_context(worker(out, model, mode, n, history, pairs)) for mode in (1, 0)]
        engines.reverse()
        first_payload = None
        for pair in range(-2, pairs):
            for mode in (pair % 2, 1 - pair % 2):
                proc, _ = engines[mode]
                lines.append(command(proc, pair))
                if pair == -2:
                    size = payload_size(n, history)
                    payload = proc.stdout.read(size)
                    require(len(payload) == size, 'short logits or token payload')
                    if first_payload is None:
                        first_payload = payload
                    else:
                        require(payload == first_payload, 'frozen D116 logits or IDs differ')
                    hashes.append(hashlib.sha256(payload).hexdigest())
                signal.alarm(0)
    return dict(ready=[state for _, state in engines], sha256=hashes, csv='\n'.join(lines) + '\n')


def isolated(out, model, mode, n):
    with worker(out, model, mode, n, 'mixed', 1) as (proc, ready):
        line = command(proc, -3)
        signal.alarm(0)
    return dict(ready=ready, memory=line)


def resource(record, mode, n):
    setup = checked_ready(record['ready'], mode, n, 'mixed')
    fields = record['memory'].split(',')
    require(fields[0] == 'memory' and len(fields) >= 5, 'invalid memory report')
    peak, live, after, *sizes = map(int, fields[1:])
    kv = n * CONTEXT * KV_TOKEN
    require(sorted(sizes) == sorted([setup['weights'], n * CONTEXT * 4, n * 17 * 4, n * 17 * VOCAB * 4,
                                     BLAS, CONTEXT * 4, VOCAB * 4, kv, WORKSPACE, 16]), 'unexpected live allocations')
    # This fixture keeps all ten explicit allocations alive through readback.
    # A larger peak signals unexpected transient storage; investigate the raw
    # observation rather than reporting it as the known fixed layout.
    require(peak == live == sum(sizes) == setup['weights'] + setup['graph'] + setup['io'] and after >= live,
            'inconsistent explicit allocation peak or CUDA snapshot')
    # cudaMemGetInfo includes driver/library allocations and unrelated users.
    # This is a maximum of snapshots, not a process-specific high-water mark.
    occupied = sum((6, 128, 512, 2016)[i % 4] + 16 for i in range(n))
    return [setup['setup_ms'], setup['buckets'], setup['weights'], setup['io'], kv, WORKSPACE, BLAS,
            peak, live - setup['io'], max(*setup['snapshots'], after), occupied, n * CONTEXT]


def compare(record, n, history, pairs):
    require(len(record['ready']) == 2 and len(record['sha256']) == 2 and
            record['sha256'][0] == record['sha256'][1] and len(bytes.fromhex(record['sha256'][0])) == 32,
            'missing or unequal reference hashes')
    for mode, data in enumerate(record['ready']):
        checked_ready(data, mode, n, history)
    batch, serial = validate(record['csv'], n, history, pairs, batch_graph=True)
    rate = [median(r['tok_s'] for r in group) for group in (serial, batch)]
    latency = [median(r['wall_ms'] for r in group) / 16 for group in (serial, batch)]
    wins = sum(b['wall_ms'] < a['wall_ms'] for a, b in zip(serial, batch))
    return [int(batch[0]['rows']), *rate, 100 * (rate[1] / rate[0] - 1), *latency,
            100 * (latency[1] / latency[0] - 1), wins, int(serial[0]['launches']), int(batch[0]['launches'])]


def run(args):
    out = args.output.resolve()
    manifest = out / 'manifest.json'
    require(Path('build').resolve() in out.parents and
            subprocess.run(['git', 'check-ignore', '-q', '--', str(manifest)]).returncode == 0,
            'run from the project root with an ignored build/ path')
    if not args.check:
        require(1 <= args.pairs <= 100, 'pairs must be 1..100')
        version = build(args, out)
        if not manifest.exists():
            save_json(manifest, version)
        require(json.loads(manifest.read_text()) == version, 'build or inputs changed; use a new directory')
    version = json.loads(manifest.read_text())
    check_manifest(version, out)
    pairs = version['pairs']
    signature = digest(manifest)
    pending = []

    def obtain(name, n, measure):
        path = out / (name + '.json')
        if not path.exists() and not args.check:
            gpu = gpu_state()
            print(f'{name}: {gpu}', file=sys.stderr, flush=True)
            if eligible(gpu, n):
                result = measure()
                result.update(manifest=signature, gpu=gpu, name=name)
                save_json(path, result)
        if not path.exists():
            pending.append(name)
            return None
        result = json.loads(path.read_text())
        require(result['manifest'] == signature and result['name'] == name and eligible(result['gpu'], n),
                f'invalid evidence: {name}')
        return result

    if args.resources:
        print('slots,mode,setup_ms,buckets,weights,bench_io,kv,workspace,blas,explicit_peak,nonbench_live,'
              'device_sample_max,written_tokens,reserved_tokens')
        for n in SLOTS:
            for mode in (1, 0):
                name = f'memory-{n}-{SIDES[mode]}'
                result = obtain(name, n, lambda: isolated(out, args.model, mode, n))
                if result:
                    print(n, SIDES[mode], *resource(result, mode, n), sep=',', flush=True)
    else:
        print('case,rows,d116_tok_s,batch_tok_s,gain_pct,d116_ms_step,batch_ms_step,latency_pct,wins,'
              'd116_launches,batch_launches')
        for n, history in CASES:
            name = case_name(n, history)
            if args.case and name not in args.case:
                continue
            result = obtain(name, n, lambda: paired(out, args.model, n, history, pairs))
            if result:
                print(name, *compare(result, n, history, pairs), sep=',', flush=True)
    if pending:
        print('deferred or missing:', ', '.join(pending), file=sys.stderr)
        return 3
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--build', type=Path, help='candidate Graph build containing the static libraries')
    parser.add_argument('--model', type=Path, default=Path('model/Qwen3-0.6B'))
    parser.add_argument('--cuda', type=Path, default=Path('/usr/local/cuda-12.6'))
    parser.add_argument('--pairs', type=int, default=8)
    select = parser.add_mutually_exclusive_group()
    select.add_argument('--resources', action='store_true', help='isolated resource runs, one worker at a time')
    select.add_argument('--case', action='append', choices=[case_name(*c) for c in CASES])
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if not args.check and not args.build:
        parser.error('measurement requires --build')
    signal.signal(signal.SIGALRM, timeout)
    try:
        sys.exit(run(args))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        sys.exit(f'frozen comparison failed: {error}')
