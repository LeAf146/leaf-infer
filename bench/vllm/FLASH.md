# leaf-infer 连续 FLASH 与 vLLM：四路同轮对照

**长输入收益明显，短输入没有稳定改善。** 在 RTX 4060 Ti 上，输入 2016 个 token、生成 32 个 token 时，leaf 使用 FLASH 后整次请求从 2230.01 ms 降至 744.13 ms，耗时减少 **66.6%**。相对同轮 vLLM 自动模式的耗时比从 **7.54× 降至 2.52×**。输入只有 6 或 128 个 token 时，生成 32 个 token 的中位耗时反而略高，不建议无条件切换默认实现。

[汇总 CSV](results-flash/summary.csv) · 原始样本：[NAIVE](results-flash/leaf.json) / [FLASH](results-flash/leaf-flash.json) / [vLLM eager](results-flash/vllm.json) / [vLLM 自动](results-flash/vllm-auto.json) · [首轮三组数据](README.md) · [项目基准](../README.md)

## 同步请求耗时

每格是 8 次正式请求的中位数，单位 ms，越低越好。两种 leaf 配置共用同一份 `generate_batch` 实现，唯一的计算选项差异是 attention。末列为 FLASH 耗时除以 vLLM 自动模式耗时，数值大于 1 表示 vLLM 自动模式更快。

| 输入 | 输出 | leaf NAIVE | leaf FLASH | vLLM eager | vLLM 自动 | FLASH / 自动 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 1 | **7.44** | 7.45 | 12.70 | 12.72 | 0.59× |
| 128 | 1 | 14.79 | **10.16** | 13.61 | 12.43 | 0.82× |
| 512 | 1 | 115.53 | 36.72 | 19.35 | **18.49** | 1.99× |
| 2016 | 1 | 1668.88 | 336.15 | 77.89 | **73.93** | 4.55× |
| 6 | 32 | 232.10 | 251.21 | 391.48 | **204.58** | 1.23× |
| 128 | 32 | 248.67 | 258.06 | 414.19 | **209.90** | 1.23× |
| 512 | 32 | 424.48 | 324.32 | 398.88 | **217.26** | 1.49× |
| 2016 | 32 | 2230.01 | 744.13 | 465.13 | **295.63** | 2.52× |

- **同属 eager**：输出 32 个 token 时，leaf FLASH 在 6、128、512 输入上快于 vLLM eager；在 2016 输入上用时是后者的 1.60 倍。vLLM eager 关闭图执行，但仍使用 Flash Attention。
- **同一 leaf 引擎**：输出 32 时，512 和 2016 输入的耗时分别降低 23.6% 和 66.6%。2016 输入时 NAIVE 的 8 次范围为 2177.56–2322.06 ms，FLASH 为 724.85–793.92 ms。6、128 输入时中位耗时分别增加 8.2% 和 3.8%，两路样本范围重叠。
- **与 vLLM 自动模式的差距**：2016 输入、32 输出时，绝对差距从 1934.38 ms 缩到 448.50 ms，缩小 76.8%。单输出请求仍差 262.22 ms，约为剩余差距的 58.5%。这是两个独立请求中位数的算术对照，不能将全部差值归因于 prefill 内核。

## 输出速率与额外 token 成本

速率按每次请求实际输出数除以整次耗时，再取中位数，包含 prefill。额外 token 成本按 `(T32 − T1) / 31` 估算，不是实测逐 token 间隔。每格依次为 **leaf NAIVE / leaf FLASH / vLLM eager / vLLM 自动**。

| 输入 | 输出 32 时的速率（token/s） | 后续每个 token 估算耗时（ms） |
| ---: | ---: | ---: |
| 6 | 137.87 / 127.38 / 81.76 / 156.45 | 7.25 / 7.86 / 12.22 / 6.19 |
| 128 | 128.69 / 124.00 / 77.26 / 152.46 | 7.54 / 8.00 / 12.92 / 6.37 |
| 512 | 75.39 / 98.70 / 80.22 / 147.35 | 9.97 / 9.28 / 12.24 / 6.41 |
| 2016 | 14.35 / 43.02 / 68.80 / 108.27 | 18.10 / 13.16 / 12.49 / 7.15 |

## 实验条件与校验

- **同机同模型**：WSL2、RTX 4060 Ti 8188 MiB、驱动 621.01，Qwen3-0.6B BF16。leaf 使用 CUDA 12.6.20、Release、sm_89。vLLM 0.11.0 V1、PyTorch 2.8.0+cu128、Transformers 4.57.1。权重与配置的 SHA-256 由汇总脚本逐组比对，保存在各 JSON 中。
- **leaf**：单请求、Contiguous KV、残差分离、eager，关闭分块和前缀复用。`CudaQwen3Engine` 保持 NAIVE，`CudaQwen3FlashEngine` 使用连续 FLASH。两者均先 gather，未启用直接分页或 Graph。[计时程序](leaf_generate.cpp) 在初始化时选择编译期特化并回报实际模式；[脚本](compare.py) 拒绝模式不符或缺少模式声明的旧二进制。公开 Engine 类型改为别名，已有源码调用方式保留，外部二进制使用方需要重编译。
- **vLLM**：两路使用 Flash Attention，`max_num_seqs=1`、`max_model_len=max_num_batched_tokens=2048`、`gpu_memory_utilization=0.55`、禁用前缀缓存。自动模式允许编译与 CUDA Graph，日志确认完成图捕获，不表示每次请求都命中图。分块预算足以一次容纳各输入。WSL 下 vLLM 提示关闭 pinned memory。
- **负载**：6-token 输入为 `Hello. Hi. Hello.` 的 ID；其他长度使用 `[9707, 13]` 重复到目标长度，不使用聊天模板。greedy，停止 ID 为 `151645`、`151643`。每个引擎按 8 种形状各预热一次，再轮换顺序测 8 轮。依次在独立进程运行 NAIVE、FLASH、vLLM eager、vLLM 自动，未交错引擎或锁频。所有比值使用本轮数据，不混用首轮计时。
- **计时边界**：输入 ID 已准备好，计至同步调用返回输出 ID。leaf 计 C++ Engine 内的调用，vLLM 计 Python `LLM.generate`，含前端和 worker 通信。两端均含调度、计算、采样与主机返回，不含加载、编译、预热、分词、反分词或网络。单输出不是客户端 TTFT。未测并发吞吐、流式服务或任意自然语言质量。
- **校验**：每配置 72 次调用，其中 64 次计入统计。共 256 个正式样本，全部达到输出预算。CSV 中 5 组比较各 8 行，每行 8/8 条生成序列逐 ID 一致。未比较跨框架全词表 logits。常规 CUDA CTest 51/51、Graph 构建 52/52 通过，旧 CSV 的 16 行已有字段复算一致。

## 复跑

在 WSL 项目根目录执行，使用[首轮报告的环境与构建命令](README.md)准备模型、CUDA 和 vLLM 虚拟环境。先重建计时目标，每次使用新目录，四路串行运行。`pass=0` 是预热；CSV 的 `baseline` 指定 `leaf_*` 各列来自哪一种 leaf 配置，`leaf_over_peer` 为该基线耗时除以 `peer` 耗时。

```bash
py="$HOME/.venvs/leaf-vllm-0.11.0/bin/python"
cmake --build build/wsl-cli --target benchmark_leaf_generate --parallel 8
out="build/compare-flash-$(date +%Y%m%d-%H%M%S)"
python3 -B bench/vllm/compare.py leaf "$out"
python3 -B bench/vllm/compare.py leaf-flash "$out"
"$py" -B bench/vllm/compare.py vllm "$out"
"$py" -B bench/vllm/compare.py vllm-auto "$out"
python3 -B bench/vllm/compare.py summary "$out" --csv "$out/summary.csv"
```

只复核已保存的数据时，不需要 GPU 或 vLLM：

```bash
python3 -B bench/vllm/compare.py summary bench/vllm/results-flash --peer leaf-flash
python3 -B bench/vllm/compare.py summary bench/vllm/results-flash --baseline leaf-flash --peer vllm-auto
```
