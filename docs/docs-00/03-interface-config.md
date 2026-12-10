# 03 接口、配置与可观测性

**假设与待确认项**　字段与命令是首版提案。C++ 类型和 CLI 拼写可在实现时细化，事件顺序、错误语义与计时边界属于验收契约。页大小 `16`、批次上限 `4`、上下文上限 `1024`、页池 `128`、生成上限 `64` 是本机 smoke 起点，需以实测显存和 kernel 支持校准。[MVP 设计与验收](MVP.md)

**目的与适用范围**　定义 CLI、测试和基准驱动对引擎的调用方式，以及能验证调度和页归属的诊断字段。

<a id="api-1"></a>

## 引擎接口

```text
submit({ request_id, input_token_ids, max_new_tokens }) → Accepted | Error
step() → { step_id, events[], has_pending, engine_state }
Token    { request_id, step_id, output_index, token_id }
Finished { request_id, step_id, reason: EOS | LENGTH, output_count }
Failed   { request_id, step_id, code, stage, output_count }
```

`Accepted` 表示请求已进入等待队列。`step()` 可以返回空事件，`has_pending` 反映引擎已接受请求的剩余工作。请求 ID 在一个引擎实例内唯一。owner 串行调用接口。每轮事件先 decode 后 prefill，同阶段按计划顺序。终态前已成功提交的 token 保持有效。调用方在收到终态事件后结束该请求的消费。基准驱动经独立的输入队列错峰提交给 owner，按生产接口推进轮次及消费事件。[每轮调度](02-design.md#design-3)

<a id="api-2"></a>

## CLI

| 模式 | 拟定入口 | 输入和输出 |
| --- | --- | --- |
| 原文续写 | `leaf-infer generate --model-dir MODEL --text 'Once upon a time' --max-new-tokens 64` | tokenizer 按原文编码。以模型 revision 所附元数据锁定特殊 token 规则。输出为新增 token 解码所得的正文 |
| Token ID | `leaf-infer generate --model-dir MODEL --token-ids-file prompt.json --max-new-tokens 64` | JSON 整数数组。输出为新增 token ID 及完成原因组成的 JSON 记录 |

一次调用选择一种输入方式。诊断走 stderr，普通输出走 stdout。Token ID 示例使用同一 checkpoint 导出的整型 `input_ids`，测试数据注明来源和编码选项。

<a id="api-3"></a>

## 错误码与阶段

| 错误码 | 触发与行为 |
| --- | --- |
| `INVALID_CONFIG` | 启动参数缺失、配置越界或输入模式冲突。初始化退出 |
| `MODEL_LOAD_FAILED` | checkpoint 文件损坏、张量不匹配、架构或 dtype 不支持。初始化退出 |
| `INVALID_INPUT` | 空输入、非法 token ID、空或重复请求 ID、`G < 1`。原子拒绝，队列与页计数不变 |
| `CONTEXT_LIMIT_EXCEEDED` | `P+G` 超出有效上下文上限。提交阶段拒绝 |
| `REQUEST_EXCEEDS_KV_POOL` | `ceil((P+G)/B)` 大于页池总页数。提交阶段拒绝 |
| `OUT_OF_MEMORY` | CUDA 分配失败。启动时退出，执行时按引擎故障处理 |
| `CUDA_EXECUTION_FAILED` | GPU 执行、同步或结果校验失败。报告失败阶段并使引擎进入失败状态 |
| `INVARIANT_VIOLATION` | 页表、页池账本、调度推进或输出约束被破坏。保留诊断并使引擎进入失败状态 |
| `ENGINE_FAILED` | 在失败状态提交请求。直接返回拒绝 |

多重输入错误按结构与 ID、上下文、总页池容量的顺序判定。等待队首的临时容量不足通过状态和 trace 表示。CLI 建议成功退出码 `0`，参数或请求问题 `2`，初始化或运行问题 `1`。错误详情含阶段、错误码与可获取的请求 ID，超限另含实际值和上限。[故障契约](02-design.md#design-6)

<a id="api-4"></a>

## 配置

| 参数 | 建议默认 | 校验与行为 |
| --- | --- | --- |
| `--model-dir` | 必填 | 可读目录，启动核对配置、权重和 tokenizer 元数据 |
| `--device` | `0` | 可见的 NVIDIA 设备索引，每进程绑定一张卡 |
| `--page-size` | `16` | 正整数，且在实际 CUDA kernel 支持列表内 |
| `--max-active-requests` | `4` | 正整数，初始化据此核对 decode 工作区 |
| `--context-limit` | `min(1024, model_limit)` | `[1, model_limit]`，以 checkpoint 解析结果为准 |
| `--kv-pool-pages` | `128` | 正整数，乘法检查溢出，按 GPU 内存账单分配。总容量小于 `context_limit` 时保留两种独立错误 |
| `--max-new-tokens` | `64` | 正整数，进入请求配置并参与上下文和容量检查 |
| `--log-level`、`--trace-file` | `info`、关闭 | 日志级别如下一节，详细 trace 为 opt-in，配置路径须可写 |
| 基准负载、到达计划、预热、重复次数、输出目录 | 来自基准配置 | 同一负载实例供两端加载，记录最终有效值。输出固定长度，关闭 EOS 提前结束和 detokenize |

CLI 参数只覆盖各自字段的默认值，启动输出最终生效配置。模型上下文由 checkpoint 声明，本地运行上限受启动配置和显存共同约束。引擎实例在初始化时选择普通生成或固定长度基准模式。普通模式从固定 checkpoint 解析 EOS ID，支持单个 ID 或 ID 列表。基准实例忽略提前 EOS，逐请求沿用 `max_new_tokens`，驱动直接消费 token ID。[显存设计](02-design.md#design-4) · [基准归档](04-benchmark.md#bench-4)

<a id="api-5"></a>

## 日志、trace 与时钟

| 事件类别 | 最少字段 | 用途 |
| --- | --- | --- |
| 启动与阶段错误 | 版本、设备、dtype、有效配置、显存账单、`code`、`stage` | 复现环境和定位故障 |
| 轮次及阶段 | `step_id`、`phase`、请求 ID 列表、写入位置、活跃数、等待数、已分配页数、预留页数 | 验证相同 decode 批次与 prefill 接纳顺序 |
| 页分配与释放 | `step_id`、动作、`request_id`、逻辑页、物理页、阶段完成状态 | 验证物理页归属与回收时序 |
| 请求采样 | `request_id`、`scheduled_ns`、`submitted_ns`、`first_token_ns`、`last_token_ns`、`finished_ns`、输出数、终态 | 回算 TTFT、TPOT 和提交偏移 |

时间戳是同一次运行内相对运行起点的单调时钟纳秒值。driver 负责测量入队提交与 token 可见时间，GPU 执行可另记录 profile 时间。`error` 记录失败，`warn` 记录配置和基准偏差，`info` 记录启动配置和运行汇总，`debug` 记录细粒度 trace。正确性演示启用调度及页 trace，计时采样关闭详细 trace，保留请求样本与低开销统计。[计时口径](04-benchmark.md#bench-3)

**评审要点**　确认拒绝的请求对状态没有副作用，确认提交规则覆盖 token ID 和 EOS，检查原始样本是否足够重算指标。
