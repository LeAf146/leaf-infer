# 02 推理引擎设计

**假设与待确认项**　首版采用单 owner 线程和一个执行 stream。每个阶段完成后提交宿主状态，页布局和算子精度策略在固定 checkpoint 冒烟后锁定。这里的接口和伪代码描述实现契约。[MVP 设计与验收](MVP.md)

**目的与适用范围**　定义 Leaf Infer 的模块关系、执行次序和 GPU 资源生命周期。字段与错误码见 [接口与配置](03-interface-config.md)，强制用例见 [测试与验收](05-verification.md#cases)。

<a id="design-1"></a>

## 模块与部署

```mermaid
flowchart LR
    CLI[CLI] --> E[引擎]
    Driver[基准或测试驱动] --> E
    E --> S[调度器]
    E --> Pool[KV 页池]
    S --> Plan[阶段执行计划]
    Pool --> Plan
    Plan --> Run[Qwen3 CUDA 执行]
    Pool -->|GPU KV 存储| Run
    Run -->|token 和完成信号| E
```

引擎独占请求状态、执行时序与事件发布。调度器根据队首、活跃请求和容量快照给出计划，页池负责落实预留及页表变更。CUDA 执行只需要阶段计划、权重和 KV 存储视图。执行接口是共享的测试接缝，调度测试可注入确定性替身，模型集成测试装配真实 CUDA 执行。CLI 和基准均经由引擎入口。部署为一个 Linux 进程绑定一张 NVIDIA GPU，本机开发环境为 WSL2。[环境与部署](06-delivery.md#ops-1)

<a id="design-2"></a>

## 请求生命周期与事件

```text
提交校验通过 → Waiting → Prefilling → Active → Finished
                               └────────────→ Finished
活跃引擎发生执行故障 → 仍未终止的请求进入 Failed，引擎停止接收请求
```

`Waiting` 请求进入 FIFO，占用请求元数据。`Prefilling` 和 `Active` 持有 KV 预留。prefill 处理输入位置 `0..P-1`，从末位置 logits 得到输出索引 0。若该 token 未终止请求，下一轮 decode 消耗它并写入 KV 位置 `P`。每成功完成一阶段才提交新增有效 KV 长度和 token。长度统计只计输出，EOS token 本身计入输出。普通模式同一输出既为 EOS 又达到长度上限时，完成原因记 `EOS`。性能模式按既定输出长度结束。

每个生成 token 都携带从 0 开始的输出索引。最后一个 `Token` 事件先于同请求的 `Finished` 事件。引擎遇到执行故障时保留同轮已成功提交的阶段事件，故障阶段的计划与临时产物留给诊断，未终止请求各收到一个 `Failed`。

<a id="design-3"></a>

## 每轮调度

```text
step()
  执行进入本轮时已活跃请求的一个 decode 批次
  提交本阶段结果，回收已完成请求的页和预留
  检查等待队首，若活跃预算和页额度均足够则接纳一个
  执行该请求的整段 prefill 并提交结果
  返回本轮事件，按 decode 阶段、prefill 阶段排列
```

活跃请求按接纳顺序排列，计划中每行记录 `request_id`、输入 token、绝对写入位置、有效 KV 长度和页表。`max_active_requests` 约束活跃集合，队首暂时放不下就保留在原位。每个正常活跃请求在一轮 decode 中最多前进一个 token。若队列非空且没有活跃请求，队首此前已通过单请求容量与上下文校验，因此应能进入 prefill。否则记录不变量错误。FIFO 可能让小请求在一个大请求之后等待，基线用该顺序换取可复现的接纳语义。

提交时用宽整数检查 `P+G` 和上限，`R = ceil((P+G)/B)` 用安全向上整除计算。一次成功接纳先取得 `R` 页逻辑额度，再开始 prefill。若 `R > pool_pages`，提交时返回 `REQUEST_EXCEEDS_KV_POOL`。若 `R > pool_pages - reserved_pages`，本轮接纳条件不成立。这样运行中的请求能继续申请物理页，队首可在活跃请求终止后取得容量。

<a id="design-4"></a>

## 页池、GPU 完成与显存

设 `L` 为层数，`Hkv` 为 KV 头数，`D` 为头维度。一组逻辑页对应的物理页 ID 在所有层共用。可先采用 `[layer, K/V, physical_page, token_offset, kv_head, head_dim]` 的视图。实际 stride 由 CUDA 执行和页池共用。BF16 的纯数据区预算为 `pool_pages × 2 × L × B × Hkv × D × 2` 字节，其中第一处乘 `2` 表示 K/V，最后一处表示 BF16 字节数。页表、设备侧元数据、对齐、权重、活动缓冲区、cuBLAS 工作区和 CUDA 运行时占用另计。

1. 对写入位置 `pos`，先按 `logical = pos / B` 扩展所属请求的页表。free list 初始按物理页 ID 升序，分配取队首，回收追加至队尾。新物理页归属记录到请求。`offset = pos % B` 给出页内位置。
2. 将该阶段的 slot、页表与有效长度传给 CUDA。写入和读取以物理页 ID 为索引。相邻逻辑页允许映射到任意不同的物理页，例如 `[7, 2, 11]`。
3. 页的所有者在 GPU 使用期间保持唯一。阶段成功并确认 stream 已完成后，提交 token 和有效长度。终止请求归还其所有物理页，并释放整个请求的预留额度。重分配只允许取自已回收的 free list。
4. 每轮检查 `0 ≤ allocated_pages ≤ reserved_pages ≤ pool_pages`，且 `free_pages + allocated_pages = pool_pages`。逐请求检查 `valid_kv_tokens ≤ table_size × B`、`table_size ≤ reserved_pages(request)`。页读范围由有效长度限制，复用页中的历史字节位于读范围之外，当前请求先写相应位置。

初始化记录页池逻辑字节量、实际设备分配以及其余主要分配类别。短输入或较小页池可用于开发和边界测试，首个实测配置和 OOM 回退记录方案见 [环境与部署](06-delivery.md#ops-1)。

<a id="design-5"></a>

## Qwen3 CUDA 执行

启动时读取模型配置、tokenizer 元数据与 Safetensors。以受支持架构和 checkpoint 的张量元数据构造权重表，验证文件区域、大小、形状、dtype 和必需张量。模型使用 BF16 权重和 KV 存储。矩阵乘法交给 cuBLAS，首版拟用 FP32 做关键归约与累加，并以逐 token 对照校验。Qwen3 的 Q/K 归一化、RoPE、GQA 头对应关系和权重绑定方式以锁定 checkpoint 及参考实现核对后固化。

| 阶段 | 输入组织 | 读取与输出 |
| --- | --- | --- |
| Prefill | 一条连续输入，位置为 `0..P-1`，写入 slots 随页表给出 | 按因果 mask 计算上下文。K/V 写入分页存储，首个输出用末位置 logits |
| Decode | 每个活跃请求一行，各行位置、有效长度和页表独立 | 每行写入当前 K/V，再读取该请求已有效的全部 K/V。greedy 输出按执行计划关联到请求 ID |

Greedy 选择最大 logits 的索引，完全相等时保留最小 token ID。CUDA 回归记录出现差异的首个位置，便于核对 Q/K 归一化、RoPE 位置与逐页 KV 内容。

<a id="design-6"></a>

## 并发与失败契约

引擎 owner 串行调用 `submit()` 与 `step()`。错峰驱动可以用独立队列接收输入和记录时间，owner 在轮次之间接管。页表、有效长度和请求状态只能由 owner 提交。批内序列共享 GPU 执行，跨请求索引从计划明确取得。启动 OOM 返回错误并终止初始化。运行阶段 OOM、CUDA 错误、页计数异常都使引擎进入失败状态。已确认安全的资源按生命周期清理，尚未确认 GPU 使用完成的页进入隔离，进程结束前不返回可分配列表。结构化错误、事件和重跑步骤见 [接口与配置](03-interface-config.md#api-3) 与 [环境与部署](06-delivery.md#ops-2)。

## ADR

| 决策 | 背景与备选 | 取舍和影响 |
| --- | --- | --- |
| ADR-001 按轮驱动，分离 prefill 和 decode | 可采用同批混排的统一 token 预算，也可沿用分段执行 | 每轮先 decode，再接纳至多一个整段 prefill，调度证据易复现。长 prompt 可能拉长当前轮，后续可用同一延迟基准量化 chunked prefill |
| ADR-002 预留额度与物理页分账 | 可启动时分配该请求的全部页，或在容量紧张时抢占并重算 | FIFO 预留保证已接纳请求可完成，实际分配仍能验证页表和页复用。额度保守估计会降低部分负载的接纳率 |
| ADR-003 以引擎事件对标延迟 | 对照可以取 HTTP 客户端时间，或取驱动可见的引擎输出 | 选引擎级时钟，使 CLI 引擎与官方 vLLM 能在同口径比较。两端驱动交付粒度须记录，HTTP 服务测量留待具备对应入口时使用 |

**评审要点**　检查 `num_valid_kv_tokens` 的语义、页表跨轮生命周期、故障后复用隔离，以及容量不足时活跃请求是否仍有前进条件。
