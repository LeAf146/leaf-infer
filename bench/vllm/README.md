# leaf-infer 与 vLLM：单请求离线生成（首轮三组）

**[P1.5 BF16 批量同步生成对照](BATCH.md)**：使用完成物理合批与整批图后的实现，覆盖 Batch 1/2/4/8；后续[三种调度预算对照](BUDGET.md)检查256分块对长输入结果的影响。本页保留旧单请求数据。

**[查看四路单请求对比：加入 leaf FLASH](FLASH.md)**。本页保留原始三组数据。该轮重新测量了全部四种配置，使用同轮 NAIVE 作为 FLASH 的基线。

**Qwen3-0.6B · BF16 · WSL2 · RTX 4060 Ti 8 GB · 上下文 2048**

生成 32 个 token 时，vLLM 自动优化模式在四种输入长度上的耗时中位数都更低。6-token 输入仅差 9.05 ms，两组样本范围重叠；2016-token 输入相差 2028.01 ms，leaf-infer 默认 Engine 的耗时是 vLLM 自动模式的 **7.20 倍**。两端都用 eager 时，leaf-infer 在 6、128-token 输入上更快，vLLM 在 512、2016-token 输入上更快。

[汇总 CSV](results/summary.csv) · [leaf 原始样本](results/leaf.json) · [vLLM eager 原始样本](results/vllm.json) · [vLLM 自动模式原始样本](results/vllm-auto.json) · [项目内部基准](../README.md)

## 1. 同步请求耗时

从已准备好的输入 ID 到同步生成调用返回输出 ID。以下是 8 次正式请求的中位数，单位 ms，越低越好。末列为 leaf 耗时除以 vLLM 自动模式耗时，大于 1 表示 vLLM 自动模式更快。

| 输入 token | 输出 token | leaf 默认 | vLLM eager | vLLM 自动 | leaf / 自动 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 1 | **8.48** | 12.94 | 21.64 | 0.39× |
| 128 | 1 | 15.39 | **13.14** | 21.73 | 0.71× |
| 512 | 1 | 121.83 | **19.42** | 21.80 | 5.59× |
| 2016 | 1 | 1777.90 | **76.53** | 79.07 | 22.49× |
| 6 | 32 | 242.52 | 389.94 | **233.48** | 1.04× |
| 128 | 32 | 262.28 | 392.73 | **237.02** | 1.11× |
| 512 | 32 | 446.74 | 397.22 | **242.24** | 1.84× |
| 2016 | 32 | 2355.08 | 452.04 | **327.08** | 7.20× |

单输出请求包括准入、prefill、第一次采样、结果返回和收尾。它既不是纯 prefill 内核耗时，也不是流式客户端 TTFT。6 输入、32 输出时，leaf 的范围为 233.53–266.55 ms，自动模式为 221.62–241.06 ms，不宜据此断言稳定领先。2016 输入、32 输出时，两者分别为 2133.88–2417.21 和 306.11–332.39 ms。

## 2. 输出速率与后续生成成本

速率是每次实际输出数除以整次请求秒数，再取中位数，包含 prefill；不是并发服务吞吐。后续生成成本取同一输入下两种输出预算的耗时中位数之差，`(T32 - T1) / 31`。它是跨请求估算，不是实测的逐 token 间隔。每格均按 **leaf / vLLM eager / vLLM 自动** 排列。

| 输入 token | 输出 32 时的速率（token/s） | 后续每个 token 的估算耗时（ms） |
| ---: | ---: | ---: |
| 6 | 131.95 / 82.08 / 137.06 | 7.55 / 12.16 / 6.83 |
| 128 | 122.01 / 81.48 / 135.01 | 7.96 / 12.24 / 6.94 |
| 512 | 71.63 / 80.56 / 132.10 | 10.48 / 12.19 / 7.11 |
| 2016 | 13.59 / 70.79 / 97.84 | 18.62 / 12.11 / 8.00 |

**长输入差距主要在首个输出阶段。** 输入 2016 个 token 时，leaf 与自动模式的单输出耗时差为 1698.84 ms，约为 32 输出总差距的 83.77%。这个比例不能直接归因到某个内核。值得优先在同一 Engine 入口对照连续 FLASH；不能套用历史模型前向的加速比推算新结果。

## 3. 比较条件

| 项目 | 设置 |
| --- | --- |
| 硬件 | 单张 NVIDIA GeForce RTX 4060 Ti 8188 MiB，计算能力 8.9，驱动 621.01，WSL2 |
| 模型 | 同一份本地 Qwen3-0.6B 权重与配置，BF16，单卡，无量化或投机解码 |
| leaf 默认 | Release、sm_89、CUDA 12.6.20；[C++ 计时入口](leaf_generate.cpp) 调用 `CudaQwen3Engine::generate_batch`，Contiguous KV、NAIVE、eager，未启用显式 FLASH、Prefix 或 Graph |
| vLLM 两组 | vLLM 0.11.0 V1、PyTorch 2.8.0+cu128、Transformers 4.57.1；`LLM.generate`，Flash Attention，`gpu_memory_utilization=0.55`，禁用前缀缓存 |
| vLLM eager | `enforce_eager=True`，禁用 CUDA Graph。eager 不代表使用 NAIVE attention |
| vLLM 自动 | `enforce_eager=False`，日志确认 torch.compile 和 CUDA Graph 捕获；仍使用本表的并发和显存约束，未逐请求追踪图命中 |
| 调度 | 单请求串行，最多一条活跃序列。上下文和每批 token 预算均为 2048。leaf 关闭分块；vLLM 启用 chunked prefill，但单条输入都在一批预算内 |
| 采样 | greedy，vLLM `temperature=0`、显式停止 ID `151645,151643`、不反分词，leaf 使用模型 EOS。最大组合 2016 + 32 = 2048 |

6-token 输入是 `Hello. Hi. Hello.` 的 `[9707,13,21018,13,21927,13]`；其余输入重复 `[9707,13]` 到目标长度。三组共用同一批预分词 ID，不加聊天模板。重复长输入用于压力测试，不能评价语言质量。

每组一次加载模型，8 个形状各预热一次，然后测 8 轮，轮换形状的起始次序。三组依次在独立进程中运行：leaf、vLLM eager、vLLM 自动。未交错运行引擎或锁定 GPU 频率。每组 72 次调用，64 次计入统计。共 192 个正式样本，全部生成满预算；两种 vLLM 模式分别与同一份 leaf 输出逐轮比较，各 **64/64 条序列逐 ID 一致**。这不证明全词表 logits 或任意输入的生成质量等价。

leaf 在 C++ 内计时，不含外部 Python 启动和标准输入输出；vLLM 在 Python 同步调用外计时，包含 V1 前端和 worker 通信。两端均排除模型加载、图编译、预热、分词、反分词、网络及样本落盘。vLLM 检测到 WSL 后关闭了 pinned memory；跳过 tokenizer 时提示无默认 EOS，因此显式传入停止 ID。两端的调用和日志开销可能影响短请求。未测原生 Linux、多用户吞吐、流式延迟或冷启动。

## 4. 复跑和复核

从 WSL 项目根目录运行，使用 Python 3.11 以上版本，本次为 3.12。vLLM 仅为外部对照依赖，不参与 C++ 构建。以下使用独立虚拟环境；已有同版本环境可直接复用。

```bash
py="$HOME/.venvs/leaf-vllm-0.11.0/bin/python"
# 仅首次创建环境时执行
python3 -m venv "$HOME/.venvs/leaf-vllm-0.11.0"
"$py" -m pip install 'vllm==0.11.0' 'transformers==4.57.1'

cmake -S . -B build/wsl-cli -DUSE_CUDA=ON -DENABLE_CUDA_GRAPH=OFF \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/wsl-cli --target benchmark_leaf_generate --parallel 8

# 每次选择新目录，三组串行执行
out="build/compare-$(date +%Y%m%d-%H%M%S)"
python3 -B bench/vllm/compare.py leaf "$out"
"$py" -B bench/vllm/compare.py vllm "$out"
"$py" -B bench/vllm/compare.py vllm-auto "$out"
python3 -B bench/vllm/compare.py summary "$out" --csv "$out/summary.csv"
```

只复核已有结果不需要 GPU 或 vLLM：

```bash
python3 -B bench/vllm/compare.py summary bench/vllm/results
python3 -B bench/vllm/compare.py summary bench/vllm/results --peer vllm-auto
```

[脚本](compare.py) 校验输入、权重与配置摘要、样本顺序、输出长度和停止条件。JSON 的 `pass=0` 是预热，`ns` 为纳秒，`tokens` 是输出 ID。CSV 的 `leaf_over_peer` 大于 1 表示该 vLLM 路径耗时更低，`first_diff_1based` 为空表示无差异。

- 权重 SHA-256：`f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`
- 配置 SHA-256：`660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd`
