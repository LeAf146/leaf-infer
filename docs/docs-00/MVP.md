# Leaf Infer MVP 设计与验收

Leaf Infer 是一个用 C++ 和 CUDA 实现的单卡 LLM 推理引擎。首版跑通 Qwen3-0.6B，并用一个可复现的场景验证连续批处理。请求 A 正在生成时，请求 B 中途到达，随后二者在同一个 decode 批次里各推进一个 token。请求完成后，它的 KV 页可由新请求复用。

## 首版范围

- 运行目标是 Linux + 单张 NVIDIA GPU。本机在 WSL2 中开发和验证，性能实验可在租用的单卡 Linux 环境复测。
- 模型为 Qwen3-0.6B，读取 Hugging Face Safetensors 权重，使用 BF16 权重和 KV cache。基础推理采用 greedy 解码，遇到 EOS 或达到 `max_new_tokens` 时完成。
- C++ 运行时负责加载权重、执行模型、调度请求和管理 KV 页。矩阵乘法使用 cuBLAS，文本分词使用现成 tokenizer。Python 用于生成参考样例和驱动 vLLM benchmark。
- CLI 支持原文续写和直接输入 token ID。正确性测试和性能对照使用 token ID，令两端的输入和实际 token 数一致。
- 首版交付指标包括正确性、连续批处理、KV 页回收复用，以及相对官方 vLLM 的实测性能差距。分块 prefill、prefix caching 和首项 CUDA 性能优化在基线建立后推进。

## 引擎设计

| 模块 | 接口与职责 |
| --- | --- |
| 引擎 | 接收请求 ID、输入 token ID 和生成上限。每次 `step()` 推进一轮，返回新生成的 token 和请求完成事件。CLI 和基准驱动使用同一接口。 |
| 调度器 | 维护等待队列和活跃请求，依据请求状态、批次上限和 KV 容量生成执行计划。执行计划记录每个请求这轮要处理的 token 及其位置。 |
| KV 页池 | 持有定长 GPU 页和请求的页表，负责预留容量、按需分配、映射和回收。可用额度和当前已分配页数分别跟踪。 |
| Qwen3 CUDA 执行 | 接收计划中的 token、位置和页表，执行 prefill 或批量 decode，返回对应请求的 greedy token。实际的 KV 写入和 decode attention 读取使用同一套页表。 |

引擎按步驱动，测试可以在指定轮次提交 B，也可以在固定时间提交一组请求。调度层可用确定性的执行结果验证排队和回收规则，端到端测试通过同一个引擎入口覆盖真实 CUDA 路径。

### 调度和容量

首版采用 FIFO 等待队列。作为起步规则，每轮先推进活跃请求的一个 decode 批次，再按容量从队首接纳至多一个新请求并完成其整段 prefill。prefill 和 decode 分开执行。新请求完成 prefill 后发出首 token，并在下一轮与其他活跃请求一起 decode。

设输入长度为 `P`，最大生成长度为 `G`，每页容纳 `B` 个 token。接纳前保守预留 `ceil((P + G) / B)` 页的额度。物理页随着 KV 写入按需分配。活跃请求的预留总量始终在页池容量内，因此它们都有足够空间推进到各自的生成上限。队首临时放不下时继续等待。单条请求超过上下文上限或页池总容量时，在提交阶段返回错误。

每个请求独占自己的物理页。GPU 按 `position / B` 查页表得出物理页 ID，用 `position % B` 得到页内偏移。引擎在该请求的相关 GPU 工作完成后归还页面并释放该请求的全部预留额度。页池应能处理一条序列的相邻逻辑页映射到非连续物理页的情况。

## 实施与验收

| 阶段 | 交付 | 通过条件 |
| --- | --- | --- |
| 单请求 | 加载权重，执行 prefill 和 decode，打通两种 CLI 输入 | 固定 checkpoint 和参考版本。同一批 token ID 样例的 greedy 输出与 Transformers 逐 token 一致。分别覆盖 EOS 和生成长度上限。 |
| 连续批处理与分页 KV | 中途接纳、容量排队、真实 GPU 页表、释放和复用 | A 生成时提交 B，验证两者进入同一个 decode 批次。构造暂时满载和单请求超容量的用例。让新请求复用刚释放的物理页，并验证跨页、非连续物理页和批内输出仍与固定参考结果一致。 |
| vLLM 对照基准 | 离线输出吞吐，以及错峰请求的 TTFT 和 TPOT | 保存固定负载、运行参数和原始结果。能够在同一环境复跑，报告两边数值和相对差距。 |

## 性能对照口径

两端使用同一张卡、同一 checkpoint、BF16、同一份输入 token ID、相同的输出长度和请求提交计划。性能用例采用 greedy，固定输出 token 数，双方都关闭 EOS 提前终止和 detokenize，并核对实际生成长度。先预热，再重复采样。记录硬件、驱动和 CUDA 版本、引擎版本、模型 revision、批次与上下文限制、KV 容量和 vLLM 的实际配置。官方 vLLM 的基准配置保留运行环境可用的默认优化，并记录为适配显存所调整的参数。

| 指标 | 负载和计时范围 |
| --- | --- |
| 离线输出 tok/s | 用单请求和整批同时提交的多请求分别测量。vLLM 侧用 `LLM.generate()`，两端都从提交已准备好的输入计到整批完成。整批实际输出 token 数除以总耗时。 |
| TTFT | 用同一份错峰到达计划重放。引擎级驱动使用单调时钟，从提交请求到收到首个输出 token，包含引擎排队时间。 |
| TPOT | 对同一批错峰请求，从收到首个 token 到收到最后一个 token 的耗时，除以实际输出 token 数减一。至少输出两个 token 的请求才纳入 TPOT 样本。 |

vLLM 延迟对照用 `AsyncLLM.generate()` 消费 `DELTA` 输出。C++ 端从引擎逐步返回的 token 事件取时间，两侧以驱动收到 token 的时刻为准。保存每个请求实际提交时间、首末 token 时间和输出 token 数，报告 TTFT 和 TPOT 的 p50 和 p95。`vllm bench serve` 在 HTTP 客户端测量流式响应的首末片段，其结果适用于 HTTP 服务对照。[vLLM 异步生成](../../../refer/vllm-main/vllm/v1/engine/async_llm.py#L758) · [vLLM HTTP 基准](../../../refer/vllm-main/vllm/benchmarks/serve.py#L678)

先在本机验证对照引擎能运行所选负载。需要换卡时，在新卡上重新跑两端。首版记录差距，基线 profile 出来后挑选一个 CUDA 热点做优化，用同卡同负载的前后测量验证收益。

## 源码参考

- **nano-vLLM** 的 `step()` 适合对照调度、执行和结果处理的衔接。[引擎循环](../../../refer/nano-vllm-main/nanovllm/engine/llm_engine.py#L49)
- **tiny-vLLM** 的 CUDA kernel 展示 decode attention 如何用页表找到 K/V。[分页 attention](../../../refer/tiny-vllm-main/src/kernels.cu#L469)
- **vLLM** 的 V1 调度器用 token 进度和每轮预算统一处理请求，可在实现分块 prefill 时参考。[V1 调度器](../../../refer/vllm-main/vllm/v1/core/sched/scheduler.py#L731)
- **vllm.cpp** 提供按 token 预算调度的原生 C++ 实现。[C++ 调度器](../../../refer/vllm.cpp-main/src/vllm/v1/core/sched/scheduler.cpp#L624)
