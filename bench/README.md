# leaf-infer Benchmark 报告

**Qwen3-0.6B · RTX 4060 Ti 8 GB · BF16 · 2048 token**

**[BF16 长上下文两阶段验收](long-context.md)**。同轮比较初始连续 FLASH 与显式连续借用版，2016 输入、1 输出的请求中位数为 345.21 → 229.23 ms（1.51×），32 输出为 766.77 → 643.84 ms（1.19×）。单独对照当前 gather 路径时，长历史 Decode 从 12.39 降至 11.70 ms/步。默认 NAIVE 不变，短输入波动和历史外部对照见报告。

**最新外部对照：[leaf NAIVE、FLASH 与 vLLM 两种模式](vllm/FLASH.md) · [四路汇总 CSV](vllm/results-flash/summary.csv)**。同轮 2016 输入、32 输出的单请求耗时中位数：leaf 默认 2230.01 ms，leaf FLASH 744.13 ms，vLLM eager 465.13 ms，vLLM 自动 295.63 ms。切换 FLASH 后，leaf 相对 vLLM 自动模式的耗时比从 7.54× 降到 2.52×。另保留[首轮三组实测](vllm/README.md)，不跨轮计算比值。

以下章节汇总[开发记录](../docs/开发记录.md)中 D039 至 D080 的历史实测，不是上述外部对照的同轮数据。各实验在不同开发阶段完成，只有同一组内的基线和候选项可直接比较。**不能将下列加速比相乘**。

## 1. 主要结论

| 关注的问题 | 同组实测 | 如何使用结果 |
| --- | --- | --- |
| 连续 KV 的长输入 prefill | 2043 token，NAIVE 1802.33 ms，FLASH 350.70 ms，**5.14×** | 长 prompt 可优先评估连续 FLASH。129 token 的 decode 未显示稳定改善。 |
| 分页 KV 的长历史 decode | 2043 token 输入后，先 gather 再做 FLASH 为 54.19 ms/步，直接读页为 14.03 ms/步，**3.86×** | 已采用分页缓存时，直接读页能省去大量逐页复制。该比值的基线不是连续 KV。 |
| 混合请求中短请求的首 token | 2 长 + 4 短，预算 2048 改为 128 后，短请求首 token 中位数从 1740 降到 **128 ms** | 长请求首 token 中位数从 1740 增至 4131 ms，整组完成也慢了 385 ms。 |
| 重复前缀 | 513 个输入 token 命中 512 个，主机首 token 从 206.65 降到 **21.52 ms** | 先确认复用长度和工作集能否留在物理池中。 |
| CUDA Graph | 位置 2046、2047 的同步墙钟从 17.52 降到 16.48 ms/步，**降低 6.0%** | 四个长位置桶初始化约 4.15 秒。需要重复命中才能摊薄开销。 |

以上均为显式实验路径。默认单卡 eager、Contiguous KV、NAIVE 及 CLI 选型没有因此改变。

## 2. 环境与计时口径

- **环境**：Windows 上的 WSL2，Ubuntu 24.04，GCC 13.3，CUDA 12.6，Release，`sm_89`。单张 NVIDIA GeForce RTX 4060 Ti，设备报告约 8188 MiB。
- **模型**：Qwen3-0.6B，28 层，16 个 Q heads、8 个 KV heads、head dim 128，词表 151936。BF16 权重和 KV，末位置输出 FP32 logits。长负载多为重复或合成 token ID，不用于评价语言质量。
- **统计**：除单次压力验证等明确注明的情况，表中取各路径耗时中位数。加速比 = 基线中位数 ÷ 候选中位数；降幅 = 1 − 候选中位数 ÷ 基线中位数。比值按未展示舍入前的数据计算。
- **范围**：完整模型用 CUDA events，首 token 和请求组完成用主机时钟，单算子用每次调用或每层耗时。CUDA events 可能包含主机提交空隙。计时不含下载、加载权重或网络服务，不代表客户端流式 TTFT；没有可直接比较的生产并发吞吐数据。

### 2048-token 容量验收

[首次压力验证 D039、D040](../docs/开发记录.md#L322) 将 `Hello.` 的 `[9707, 13]` 重复到 2048 个 ID，执行 28 层整段 prefill。单次 CUDA events 耗时 **2287.72 ms**；每层写满 128 个 16-token 逻辑块，末位置全词表 logits 有限，预测 ID `9707`，未发生 OOM。该记录不是下节 2043-token 配对计时的基线。

CUDA 同步点采样的整卡已用显存依次为：启动 1124 MiB，权重上传后 2262 MiB，KV 和执行器预分配后 4300 MiB，prefill 完成后 4306 MiB。另以 500 ms 间隔采样，最高观察到约 4794 MiB 已用。采样含驱动、桌面和其他上下文，不能当作单进程瞬时峰值。

## 3. 完整模型对照

同一组共享权重、流和 cuBLAS 上下文，使用独立 KV。每种输入额外预热 2 对，交替先后顺序测 8 对。prefill 包含 embedding、28 层、KV 操作、LM head 和第一次 GPU greedy；decode 为随后 4 步耗时除以 4。两路各自回馈采样结果。初始化、请求准备与回收、输入上传和结果回读不计入。2043 个输入加 5 次预测恰好占满 2048 的预算。

| 缓存与变更（基线 → 候选） | 输入 token | Prefill（ms） | 比值 | Decode（ms/步） | 比值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 连续 KV，分离 → 残差融合 | 129 | 17.7027 → 18.6486 | 0.95× | 8.5661 → 8.6456 | 0.99× |
| 连续 KV，NAIVE → FLASH | 129 | 17.0501 → 11.5692 | 1.47× | 7.7970 → 7.7345 | 1.01× |
| 连续 KV，NAIVE → FLASH | 2043 | 1802.330 → 350.696 | 5.14× | 17.7384 → 13.3367 | 1.33× |
| 分页 KV，gather + FLASH → FLASH_PAGED | 129 | 16.5033 → 13.9862 | 1.18× | 10.1892 → 6.8086 | 1.50× |
| 分页 KV，gather + FLASH → FLASH_PAGED | 2043 | 426.768 → 405.137 | 1.05× | 54.1852 → 14.0302 | 3.86× |

**连续 FLASH**：2043-token 输入的 prefill 和 decode 均在 8/8 对中更快；129-token decode 只有 3/8 对更快。**直接分页**：长输入两阶段均为 8/8 对更快。计时包含序列页号上传，但两个计时窗口内的 decode 均未跨页；跨页另用 32-token 输入验证正确性。

**残差融合**：独立 BF16 add + RMSNorm 在宽度 1024、2048 行下的诊断耗时约为 64.76 → 33.88 µs，完整模型却没有改善。保留显式选择，不以单算子结果替换默认实现。

来源：[D071、D072 残差融合](../docs/开发记录.md#L645) · [D074 连续 FLASH](../docs/开发记录.md#L679) · [D078 直接分页](../docs/开发记录.md#L746)。

## 4. 请求调度与前缀缓存

### 4.1 Chunked Prefill

长请求含 2040 个输入 ID，短请求使用 `Hi.` 等短文本，每请求生成 8 个 token。每个预算预热一次，轮换顺序测 3 轮。2048 表示关闭分块。首 token 时间从调度循环开始算到首个采样结果；gap 指短请求连续两个采样结果的间隔。各百分位先按轮计算，再取三轮中位数，单位均为 ms。

| 请求组 | 预算 | 长首 token P50 | 短首 token P50 | 短 gap P50 / P95 | 整组完成 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 长 + 1 短 | 128 | 1922 | 77 | 84 / 129 | 2041 |
| 1 长 + 1 短 | 512 | 1727 | 453 | 27 / 740 | 1885 |
| 1 长 + 1 短 | 2048 | 1719 | 1719 | 24 / 28 | 1892 |
| 1 长 + 3 短 | 128 | 1943 | 81 | 85 / 130 | 2065 |
| 1 长 + 3 短 | 512 | 1779 | 474 | 38 / 757 | 2310 |
| 1 长 + 3 短 | 2048 | 1730 | 1730 | 38 / 39 | 2307 |
| 2 长 + 4 短 | 128 | 4131 | 128 | 254 / 439 | 4718 |
| 2 长 + 4 短 | 512 | 3540 | 596 | 63 / 1314 | 4400 |
| 2 长 + 4 短 | 2048 | 1740 | 1740 | 62 / 1718 | 4333 |

预算 128 在三种负载下均让短请求最早拿到首个 token，但整组完成最快的预算分别是 512、128 和 2048。每条短请求只有 7 个间隔，单短请求的 P95 实际是当轮最大值。固定请求组未模拟随机到达，不宜据此制定线上 P95 目标。采用[有预热和轮换的 D052、D053](../docs/开发记录.md#L446)，不混用 D051 的早期顺序测量。

### 4.2 Prefix Cache

同一显式 Prefix Engine，NAIVE、4 个活跃槽、预算 128、物理池 96 块、索引上限 64 块。预热一对，测三对，每对先清索引，再按冷、热顺序运行相同请求。清索引不计时。**主机首 token** 指批次采样同步到主机的时刻；**整组完成** 包含准入、计算、发布、采样和回收。

| 负载 | 实际 prefill token，冷 → 热 | 长请求主机首 token（ms） | 整组完成（ms） |
| --- | ---: | ---: | ---: |
| 513 输入，输出 8 | 513 → 1 | 206.646 → 21.521 | 380.157 → 192.221 |
| 1025 输入，输出 8，加 3 个短请求各输出 1 | 1033 → 9 | 705.451 → 57.366 | 960.409 → 304.334 |

两组冷热输出 ID 均一致。混合组内短请求的主机首 token 为 75.631 → 57.366 ms。表中时间均取自[带首 token 观测的 D067](../docs/开发记录.md#L614)；[D066](../docs/开发记录.md#L606) 是另一次仅测整组完成时间的实验，不能用两轮数据相减估算 decode 耗时。

**容量压力**：两条首个 ID 不同的 513-token 请求按 A → B → A → B 串行执行。索引预算同为 64 块，64 块物理池四次全未命中；66 块池后两次各复用 512 个 token。第二次 A 的主机首 token 从 284.659 降至 29.474 ms，第二次 B 从 281.959 降至 28.713 ms。两种池的原始 KV 容量为 112 和 115.5 MiB。只比较了两个容量点，不能证明 66 块是最小可行容量。该组数据来自 [D068](../docs/开发记录.md#L620)，后续 [D069、D070](../docs/开发记录.md#L633) 调整过驱逐和准入顺序。

## 5. 算子与分页开销

固定 2048 KV、16 个 Q heads、8 个 KV heads、head dim 128、BF16 因果模式。下表单位为 **µs/层**。左侧来自 [D073](../docs/开发记录.md#L662)，预热 2 对后交替测 6 对；右侧来自 [D077](../docs/开发记录.md#L727)，9 个阶段各预热一次后轮换 9 轮，每次连续处理 28 层再均摊。两边是独立实验，只在同列内比较。

| Query 行数 | 连续张量 NAIVE → FLASH | 比值 | 交错分页 gather + FLASH → 直接读页 | 比值 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 409.783 → 191.949 | 2.13× | 1819.03 → 279.98 | 6.50× |
| 128 | 10367.3 → 1635.67 | 6.34× | 2877.00 → 1368.96 | 2.10× |
| 2048 | 68377.1 → 10934.8 | 6.25× | 11303.40 → 10225.60 | 1.11× |

[分项测量 D075](../docs/开发记录.md#L696) 解释了为什么长历史 decode 受益较大：2048 KV 时每层 K/V 合计 8 MiB，连续 gather 提交 2 次设备拷贝，16-token 分页需要 256 次。单 query 下，连续、顺页、交错分页的独立 gather 中位数分别为 63.89、1485.60、1458.52 µs。页号相邻并不能消除逐页提交成本。

直接读页也有寻址成本。D077 同轮的连续缓存 `gather + FLASH` 为 212.04 µs/层，仍低于交错分页直接读页的 279.98 µs/层。D077 不含首次页号上传、KV 追加或其余模型计算，因此 **6.50× 是局部收益，3.86× 才是同类分页模型的 decode 对照**。

## 6. CUDA Graph

显式 Contiguous KV + NAIVE 执行器，仅精确匹配物理槽 0 的单行 decode。每轮连续提交两步给定输入，中间不等待；预热 2 对，交替测 10 对，取每步中位数。表中均为 **eager → Graph，ms/步**。三种计时互相重叠，不可相加。

| 绝对位置 | 主机提交 | CUDA events | 提交至同步返回 | 墙钟降幅 |
| --- | ---: | ---: | ---: | ---: |
| 6、7 | 3.13291 → 0.02214 | 6.54336 → 5.33681 | 6.59010 → 5.36965 | 18.5% |
| 512、513 | 3.58831 → 0.02701 | 9.47257 → 8.16665 | 10.28740 → 8.87017 | 13.8% |
| 2046、2047 | 3.41341 → 0.02815 | 16.40880 → 15.61080 | 17.52450 → 16.47620 | 6.0% |

- 短测为每槽容量 32、两槽；长测为容量 2048、单槽。最终每组墙钟均有 10/10 对改善，首次长测末两位置的降幅约 3.5%。不含构造、prefill、采样、输入上传及结果回读。
- 长测四个位置桶各 591 个节点，构造两次实测为 4.28 和 4.15 秒，含真实前缀预热、图捕获、实例化和同步。长位置每步只节约约 1 ms，不建议为全部位置预建图。
- 同容量空桶前测、四桶、空桶后测的整卡可用显存分别减少 2042、2070、2040 MiB。空桶仍是含固定工作区的 Graph 执行器。差值 28–30 MiB 不是 Graph 独占显存或瞬时峰值。

来源：[D079 捕获和回退](../docs/开发记录.md#L763) · [D080 长短位置复测](../docs/开发记录.md#L780)。

## 7. 正确性门槛

- 连续 FLASH 改变归约顺序。D074 对相同输入形状检查全词表 FP32 logits 有限，逐元素满足 `abs(actual - ref) <= 0.35 + 0.01 * abs(ref)`，并要求 greedy ID 完全一致。该阈值只用于已有 BF16 夹具。
- D078 在相同物理页映射下，6-token、32-token 跨页 decode、129-token 整段及分块共 20 行全词表 logits 逐字节一致。独立 Transformers 参考的 2048-token 末位置预测为 `9707`，最大绝对误差 0.351691，RMSE 0.0830219。未比较该输入所有位置的 logits。
- D080 长测共 76 行输出与独立 eager 逐字节一致。位置 2045 未命中时回退，2046、2047 命中；写满后重复提交末位被拒绝。
- D079 的 Graph、常规 CUDA、CPU-only 全量 CTest 分别为 52/52、51/51、29/29。D080 只重跑相关 4 项，全部通过。以上是对应阶段的历史结果，此次整理没有重新运行 GPU 或 CTest。

## 8. 复跑方法

以下命令在 WSL 的 `leaf-infer` 项目根目录执行，需已准备本地 `model/Qwen3-0.6B` 和 CUDA 12.6。GPU 测量串行执行，避免其他任务抢占显卡。不同机器请调整编译器路径和 GPU 架构。

```bash
model=model/Qwen3-0.6B
cmake -S . -B build/wsl-cli -DUSE_CUDA=ON -DENABLE_CUDA_GRAPH=OFF \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/wsl-cli --parallel 8
ctest --test-dir build/wsl-cli --output-on-failure

# 容量、调度、前缀命中与容量压力
build/wsl-cli/test_qwen3_context_cuda "$model"
build/wsl-cli/benchmark_chunked_cuda "$model" all
build/wsl-cli/benchmark_prefix_cuda "$model"
build/wsl-cli/benchmark_prefix_cuda "$model" pressure

# 完整模型：残差融合、连续 FLASH、相同分页映射下的直接读页
build/wsl-cli/test_qwen3_fused_residual_cuda "$model" --benchmark
build/wsl-cli/test_qwen3_fused_residual_cuda "$model" --flash --benchmark
build/wsl-cli/test_qwen3_fused_residual_cuda "$model" --flash-paged --benchmark

# 单算子与分页分项
build/wsl-cli/test_add_rms_norm_cuda
build/wsl-cli/test_attention_flash_cuda --benchmark
build/wsl-cli/benchmark_kv_flash_cuda
```

```bash
# Graph 使用独立构建目录，避免改变常规构建选项
cmake -S . -B build/wsl-graph -DUSE_CUDA=ON -DENABLE_CUDA_GRAPH=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/wsl-graph --parallel 8 --target test_executor_graph_cuda
build/wsl-graph/test_executor_graph_cuda model/Qwen3-0.6B --benchmark
build/wsl-graph/test_executor_graph_cuda model/Qwen3-0.6B --long-context
```

**数据留存**：历史记录中 D075 和 D077 的逐轮样本曾分别保存在 `build/d075-before/samples-utf8.csv`、`build/d077-before/paired.csv`。它们属于本机构建产物，清理构建目录后可能不存在。本报告未将汇总值还原为原始样本。复跑建议同时保存实际命令、版本、GPU 占用和每轮输出，尤其不要把驱逐策略变更前后的结果当作同一次实验。
