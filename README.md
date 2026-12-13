# leaf-infer

A minimal C++20 Qwen3-0.6B inference engine. The single-request CUDA CLI defaults to BF16 weights, contiguous KV and eager NAIVE attention. It has no third-party C++ runtime dependencies; CUDA Runtime and cuBLAS are platform SDKs.

## Build (WSL Ubuntu 24.04)

CPU-only reference and tests:

```bash
cmake -S . -B build/cpu -DUSE_CUDA=OFF -DBUILD_TESTING=ON
cmake --build build/cpu --parallel
ctest --test-dir build/cpu --output-on-failure
```

NVIDIA CUDA build (example: RTX 4060 Ti / sm_89):

```bash
cmake -S . -B build/cuda \
  -DUSE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/cuda --parallel
ctest --test-dir build/cuda --output-on-failure
```

## Run

Use the local Qwen3-0.6B model directory (or another checkpoint that exactly matches the currently supported Qwen3-0.6B profile):

```bash
./build/cuda/leaf-infer \
  --model model/Qwen3-0.6B \
  --prompt 'Hello.' \
  --max-new-tokens 32
```

`--max-new-tokens` defaults to 32. Prompt tokens plus generation budget are limited to 2,048; over-budget requests fail before weights are uploaded. Greedy generation stops at either configured EOS token. Only completion text goes to stdout, with a trailing newline. `--diagnostics` writes the selected path and, for Graph, actual replay counts to stderr.

### Select an execution path

```bash
model=model/Qwen3-0.6B
./build/cuda/leaf-infer --model "$model" --prompt 'Hello. Hi. Hello.' \
  --attention flash-fast --max-new-tokens 4 --diagnostics
```

`--attention` accepts `naive`, `flash`, `flash-borrowed`, `flash-fast` or `flash-paged`. Only `flash-paged` uses a device page table. It does not enable cross-request prefix reuse.

For weight-only inference, pass **one** of `--w8 FILE` or `--w4 FILE` and keep `--model` for the config and tokenizer. Both select `flash-fast`. Convert from the original BF16 model with [the W8 tool](tools/quantize_w8.py) or [the W4 tool](tools/quantize_w4.py) using `--ls3` for W4. The CLI rejects uncalibrated W4. Quantization can change output substantially, especially for W4. See the [quality checks](docs/开发记录.md#L1223).

For Graph, add `-DENABLE_CUDA_GRAPH=ON` to the CUDA configuration and rebuild. `--graph` explicitly selects BF16 `flash-fast` with contiguous KV. Limit capture with `--graph-steps N` (1 to 31, default 31). Only the first `min(N, max(0, budget - 1))` decode positions are captured; prefill and uncaptured steps use eager execution. A one-shot CLI run pays setup cost every time. This example exercises one replay and two eager decode steps on the local model:

```bash
./build/cuda/leaf-infer --model model/Qwen3-0.6B --prompt 'Hello. Hi. Hello.' \
  --max-new-tokens 4 --graph --graph-steps 1 --diagnostics
```

Use `--graph-dynamic` **instead of** `--graph` for dynamic positions with contiguous `flash-fast` and BF16, W8 or W4-LS3. It records two graphs covering the full 2,048-token context. The first output comes from eager prefill. The remaining decode steps can replay past the exact mode's 31-step limit. The CLI constructs a fresh engine each time; use the [C++ online API](docs/开发文档.md#L326) to reuse it across requests.

```bash
./build/cuda/leaf-infer --model model/Qwen3-0.6B --prompt 'Hello. Hi. Hello.' \
  --max-new-tokens 40 --graph-dynamic --diagnostics
```

Add `--w8 FILE` or `--w4 FILE` to that command for quantized decode. `--graph-steps` applies only to `--graph`. Incompatible options are errors. Use `--help` for the capabilities of the installed build.

## Current scope

- The CLI runs one synchronous request. The C++ engines also support continuous batching, chunked prefill and an explicit online prefix cache. No server, chat template or streaming CLI.
- CPU builds provide format/state tests, FP32 reference operators and sampler, not full-model inference.
- Graph and quantization are opt-in. The CLI uses contiguous KV for both graph modes. PD and multi-GPU are outside the single-GPU implementation.
- CTest includes a real local-model CUDA smoke path. Passing smoke confirms finite full-model prefill/decode execution; authoritative Transformers logits/token parity remains a separate validation requirement.
- See [docs/开发文档.md](docs/开发文档.md) for architecture and [docs/开发记录.md](docs/开发记录.md) for decisions and actual test results.
