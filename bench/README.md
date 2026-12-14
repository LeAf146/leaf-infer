# leaf-infer Benchmark 报告

**Qwen3-0.6B · RTX 4060 Ti 8 GB · BF16 · 2048 token**

## 批量推理基线（D117）

[解码程序](batch_decode.cpp) 和 [采样及校验脚本](batch_decode.py) 测量 D116 连续 KV、BF16 FlashFast 的**逐行**执行。仅在 Linux、CUDA、Graph、测试均启用时提供显式构建目标，默认构建不编译此程序。运行前在 WSL 项目根确认设备 0 为目标卡，使用本地模型，并避免其他 GPU 任务。

```bash
b=build/batched-inference/d117/graph
cmake -S . -B "$b" -DUSE_CUDA=ON -DENABLE_CUDA_GRAPH=ON -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build "$b" --parallel 8 --target benchmark_batch_decode
out=build/batched-inference/d117/local-run
python3 -B bench/batch_decode.py "$out" --binary "$b/benchmark_batch_decode" --case b4-mixed --case b1-128
python3 -B bench/batch_decode.py "$out" --binary "$b/benchmark_batch_decode"
python3 -B bench/batch_decode.py "$out" --check
```

- 脚本按输出目录记录程序、驱动脚本、权重的 SHA-256 和轮数。`--check` 仅复核已有结果。默认预热 2 对、交替测 8 对；`--pairs` 可选 1 到 100。返回 3 表示有未测项；输入未变时可原样续跑，不覆盖已完成样本。换输入要用新目录。单测前要求 GPU 利用率不超过 15%，可用显存至少 5000 MiB（8 槽为 6100 MiB）。这些是启动前检查，并非全程独占保证。
- Batch 1、2、4、8 分别测相同历史 6、128、512、2016；另外对 2、4、8 测 `mixed`（按上述顺序循环分配历史）与 `vary`（混合历史，每步活动行数从 1 循环到 B）。行序随步变化，未调度的槽保持原位置。`vary` 不是在线请求到达或缓存命中测试。
- 每个窗口连续提交 16 步，按请求回馈设备 greedy，主机墙钟从提交到最后一次同步，含 GPU 采样，不含上传、建图、预填充、回读校验和释放。吞吐为实际解码行数除以墙钟秒数。`submit_ms` 与 `wait_ms` 分别计主机提交和等待；CUDA `event_ms` 与它们重叠。各列独立取中位数，不能相加。此处不报告 TTFT 或在线延迟分位数。
- 原始 CSV 中 `mode=0` 为空桶 FlashFast eager，`mode=1` 为 D116 的动态位置图。两路使用独立 KV，比较所有输出行的全词表和 GPU greedy。GNU ld 包装只计项目直接提交的 SDK 调用；`gemm_n1` 是 cuBLAS 列主序参数 `n=1` 的调用次数，`kernels` 不含库内部或图内节点。图重放期间主机 GEMM 为 0 不代表图内没有 GEMM。D117 的计数断言只适用于原逐行路径。

**验收约定**：主负载为 `b4-mixed` 的 4 个有效行、64 个解码 token；首要参照为同轮 D116 逐行动态图，另报 eager。Batch 1 按四种历史分别保护中位延迟，`b1-128` 为快速检查项。使用相同工作量和交替运行的配对窗口；后续判定使用两路各自的吞吐中位数之比与延迟中位数之比，不用不同时段的历史值计算达标。见 [D117 实测](../docs/开发记录.md#L1606)。

### 逐行解码分项诊断（D118）

在上述 Linux Graph 配置下，另编译诊断目标。它使用同一份批次计划，只在 16 个解码步的第 8 步使用[分段事件](batch_decode_profile.h)，普通吞吐基准不启用这些事件。两个目标请使用不同的输出目录。以下命令在 WSL 的项目根运行：

```bash
b=build/batched-inference/d118/graph
cmake -S . -B "$b" -DUSE_CUDA=ON -DENABLE_CUDA_GRAPH=ON -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build "$b" --target benchmark_batch_profile --parallel 8
out=build/batched-inference/d118/local-profile
cases=(--case b1-128 --case b2-mixed --case b4-mixed --case b8-mixed --case b4-6 --case b4-2016 --case b4-vary)
python3 -B bench/batch_decode.py "$out" --profile --binary "$b/benchmark_batch_profile" "${cases[@]}"
python3 -B bench/batch_decode.py "$out" --profile --check "${cases[@]}"
```

每个模式都运行两次相同计划，交替先后：一次只在采样步首尾放事件，另一次标记内部边界。`step_overhead_pct` 和 `window_overhead_pct` 分别为采样步与整窗口的配对变化率，负值也保留。详细计时用来判断优化优先级，不能替代无分段标记的吞吐对照。

- eager 的 `projection_us` 是 28 层 QKV、O、Gate/Up、Down 投影区间总和，`projection_head_pct` 再计入输出头。`append_us` 覆盖两次 K/V 写入，`attention_us` 含直接读 KV 与注意力计算，两者不能再拆为独立读取和计算时间。`layer0_us` 到 `layer27_us` 是跨行按层聚合的区间，已包含在分项内，不能重复相加。
- Graph 单独测暂存、整图执行、logits 拷贝及采样。`host_graph_us` 是所测一步全部图启动 API 的主机耗时，与设备区间重叠。任一路径未观测的字段记为 0，不表示另一条路径对应的设备工作消失了。各项取独立中位数，不能用中位数相加验证覆盖关系。
- 分段依赖 D116 固定的单行 GEMM 形状和提交顺序。调用序列或输出布局不符合预期时应拒绝采样。后续物理批量候选不能直接复用这份单行归因协议。详见 [D118 实测](../docs/开发记录.md#L1625)。

### 批量冷热前缀（D119）

[分页前缀基准](batch_prefix.cpp) 通过 `CudaQwen3PrefixEngine::generate_batch` 测 BF16 分页 eager 和逐行分页图。[驱动脚本](batch_prefix.py) 交叉检查真实图启动、每批 256 token 的调度顺序、命中及页数。它不会把一个启动当作一批。WSL 项目根运行：

```bash
b=build/batched-inference/d119/graph
cmake -S . -B "$b" -DUSE_CUDA=ON -DENABLE_CUDA_GRAPH=ON -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build "$b" --target benchmark_batch_prefix --parallel 8
out=build/batched-inference/d119/local-prefix
python3 -B bench/batch_prefix.py "$out" --binary "$b/benchmark_batch_prefix" --case b4-2016
python3 -B bench/batch_prefix.py "$out" --binary "$b/benchmark_batch_prefix"
python3 -B bench/batch_prefix.py "$out" --check
```

- Batch 1、2、4、8 各测 129、513、2016 个输入 token，同一组请求的输入相同，各生成 32 个 token。页宽 16，冷批预留 `B × ceil((L + 32) / 16)` 页，所有请求在第一次前向前完成绑定。清空索引后先测全冷，再保留索引测全热，最多复用 `floor((L − 1) / 16)` 个整页。与 D112 先等待再命中的在线场景不同。
- 计时从调用到整组结果返回，包括准入、分块预填充、解码、采样和释放，不含上传、构造、清空索引及输出校验。首 token 时间从调用开始，到该请求首个采样结果同步至主机为止；同一批完成首次采样的请求共享时间戳。`ttft_ms` 按请求顺序用分号分隔。每组报告正式轮的请求中位数及最近秩 P95、P99；默认只有 8 至 64 个相关样本，P99 是样本最大值，不能当作线上尾延迟保证。
- `--pairs`、`--case`、`--check` 与 D117 语义相同。返回码 3 表示有场景尚未取得合格样本；可在显卡空闲后用同一命令续跑。单独保存不同基准的输出目录。此处的冷热差异不计入 BF16 纯解码的吞吐提升目标。见 [D119 实测](../docs/开发记录.md#L1645)。

### BF16 多行投影（D120）

`benchmark_batch_projection` 复用 D117 的同一批次计划，交替运行显式多行 eager（`mode=0`，`projection-eager`）和原逐行动态位置图（`mode=1`，`row-graph`）。两路使用独立连续 KV，比较每个位置的完整 logits、GPU greedy 与主机 argmax。只计 16 步解码、设备采样及末次同步。候选未启用图；单行仍走原 eager，因此此实验不代表最终的单行分流策略。不要将 `--projection` 与普通或 `--profile` 样本混用。

```bash
b=build/batched-inference/d120/graph
cmake -S . -B "$b" -DUSE_CUDA=ON -DENABLE_CUDA_GRAPH=ON -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build "$b" --target benchmark_batch_projection test_batched_decode_cuda --parallel 8
ctest --test-dir "$b" --no-tests=error --output-on-failure -R '^execution[.]batched_decode_cuda$'
"$b/test_batched_decode_cuda" model/Qwen3-0.6B --long
out=build/batched-inference/d120/local-projection
cases=(--case b4-mixed --case b1-6 --case b1-128 --case b1-512 --case b1-2016 --case b2-mixed --case b8-mixed --case b4-vary --case b4-2016)
python3 -B bench/batch_decode.py "$out" --projection --binary "$b/benchmark_batch_projection" "${cases[@]}"
python3 -B bench/batch_decode.py "$out" --projection --check "${cases[@]}"
```

`gemms` 只计主机直接发出的 cuBLAS 调用；`projections` 通过投影核的线程块形状统计，已包含在 `kernels` 内。多行时每步有 28 × 7 次共享权重的层内投影核和 1 次输出头 cuBLAS GEMM；`head_rows` 为这些输出头调用的行数之和。有效行数为 1 时沿用原来的 113 次单行 GEMM。逐行重放一侧的图内节点不计入主机 GEMM 数。见 [D120 实测与单行限制](../docs/开发记录.md#L1670)。

### BF16 连续 KV 批量注意力（D121）

沿用上节构建选项、目标、`--projection` 和 9 组 `cases`，把构建目录和输出目录分别改为 `build/batched-inference/d121/graph`、`build/batched-inference/d121/local-projection`。不要在原 D120 结果目录换用新程序。`projection-eager` 仍指显式多行执行器，本版已包含批量 RoPE、K/V 写入和按序列可见长度分流的注意力；`row-graph` 仍按行重放。逐行图和批量 eager 不可分别取不同时段的历史数据比较。

`test_batched_decode_cuda` 在 CUDA 与 Graph 构建都可运行。多行纯解码时，每层一次联合旋转与写入，每种实际出现的注意力路径各一次网格启动。混合长短历史每层两次注意力启动，但每行只执行匹配的路径。`b4-mixed` 的 `d2d=64` 为 16 步、每步 4 个分散的 logits 输出，不再包含逐行 token 或 KV 拷贝。`kernels` 包括采样，不含 cuBLAS 内部启动；专项测试按前向单独计数，不含采样。详见 [D121 实测](../docs/开发记录.md#L1697)。

### BF16 分页合批与前缀复用（D122）

在 `PrefixCacheOptions` 中显式设 `execution = PrefixExecution::FlashPagedBatch`。同步 `generate_batch` 和在线 `submit_request` / `poll` 共用此配置。BF16 的 2 至 8 行纯解码可合批；单行、超过上限、预填充及混合批保留逐行 eager。D127 起也可显式传入 W8 或 W4-LS3。普通 CUDA 构建即可运行；基准需要 Graph 构建作为逐行重放参照。

```bash
b=build/batched-inference/d122/local-graph
cmake -S . -B "$b" -DUSE_CUDA=ON -DENABLE_CUDA_GRAPH=ON -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build "$b" --parallel 8 --target benchmark_batch_prefix_physical test_batched_decode_cuda test_engine_prefix_cuda
ctest --test-dir "$b" --no-tests=error --output-on-failure -R '^execution[.](batched_decode|engine_prefix)_cuda$'
"$b/test_batched_decode_cuda" model/Qwen3-0.6B --long
out=build/batched-inference/d122/local-prefix
python3 -B bench/batch_prefix.py "$out" --batched --binary "$b/benchmark_batch_prefix_physical"
python3 -B bench/batch_prefix.py "$out" --batched --check
```

沿用 D119 的 12 组负载、256-token 调度预算、每请求 32 个生成 token 和先冷后热顺序。`mode=0` 是分页合批 eager，`mode=1` 是逐行分页图。`physical_widths` 是字符串，每个数字对应一个多行纯解码批，按提交顺序记录 28 层旋转写入与分页注意力网格的共同 z 维。单行、混合回退和逐行图均不写入该串；空串不是缺测。`eager_rows` 仍包含合批 eager，不能用它推断物理批量。驱动按调度顺序核对整串，并拒绝混用旧样本。返回码 3 时等显卡空闲后原命令续跑。对照的是整组耗时，不替代 D117 纯解码验收。见 [D122 实测](../docs/开发记录.md#L1724)。

### BF16 连续 KV 整批图（D123）

`CudaQwen3GraphExecutor` 传入显式流、空位置列表、`CudaAttentionMode::FlashFast` 和 `PositionMode::Batched`。单行保留原短、长历史图；从 2、4、8 行桶中选择能容纳有效行的最小桶。工作区不足以构建目标桶、超过 8 行或含预填充时整批回退。`PositionMode::Dynamic` 仍按行重放，用作同一进程内的参照。

```bash
b=build/batched-inference/d123/local-graph
cmake -S . -B "$b" -DUSE_CUDA=ON -DENABLE_CUDA_GRAPH=ON -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build "$b" --parallel 8 --target benchmark_batch_graph test_batch_graph_cuda
ctest --test-dir "$b" --no-tests=error --output-on-failure -R '^execution[.]batch_graph_cuda$'
"$b/test_batch_graph_cuda" model/Qwen3-0.6B --long
out=build/batched-inference/d123/local-decode
python3 -B bench/batch_decode.py "$out" --batch-graph --binary "$b/benchmark_batch_graph"
python3 -B bench/batch_decode.py "$out" --batch-graph --check
```

`mode=0` 为整批图，`mode=1` 为逐行图。两路均执行 16 步，按实际生成行数计吞吐。C++ 逐步核对成功的 `cudaGraphLaunch`；Python 复核每窗启动、显式 kernel、分散输出字节数、显存分配和同步次数。整批图每窗启动 16 次，另有 16 次设备行暂存和 16 次批量 greedy，图内节点不在显式 kernel 数内。`--case b4-mixed` 可单独跑主要场景；返回码 3 表示负载门槛下仍有缺测，用同一命令续跑。见 [D123 实测](../docs/开发记录.md#L1755)。

### BF16 分页整批图与前缀命中（D124）

在 Graph 构建中显式设置 `PrefixCacheOptions::execution = PrefixExecution::FlashPagedBatchGraph`。同步 `generate_batch` 和在线 `submit_request` / `poll` 使用同一执行器。直接调用可用 `CudaQwen3GraphExecutor(config, weights, pages, CudaQwen3GraphExecutor::PositionMode::Batched)`，传入空的 BF16 分页池；原三参数入口仍按行重放。单行沿用原图，2 至 8 行按 2、4、8 向上选桶。混合批与无可用桶的合法批在提交前整体回退。量化执行器见 [D127](#L185)。

```bash
b=build/batched-inference/d124/local-graph
cmake -S . -B "$b" -DUSE_CUDA=ON -DENABLE_CUDA_GRAPH=ON -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build "$b" --parallel 8 --target benchmark_batch_prefix_graph test_batch_graph_cuda test_engine_prefix_cuda
ctest --test-dir "$b" --no-tests=error --output-on-failure -R '^execution[.](batch_graph|engine_prefix)_cuda$'
"$b/test_batch_graph_cuda" model/Qwen3-0.6B --long
out=build/batched-inference/d124/local-prefix
python3 -B bench/batch_prefix.py "$out" --batch-graph --binary "$b/benchmark_batch_prefix_graph"
python3 -B bench/batch_prefix.py "$out" --batch-graph --check
```

`mode=0` 为整批分页图，实际成功启动次数等于 `replay_batches`；`mode=1` 为逐行分页图，启动次数等于 `replay_rows`。`graph_handles` 按该进程中第一次出现的顺序把成功启动的句柄标记为 A、B 等，字符不是批宽。离线脚本按 256-token 调度预算推导有效行和图桶，逐窗核对完整序列、复用、回退与缓存统计。`--case b4-2016` 可单独测四行长提示，返回码 3 时待显卡空闲后原命令续跑。与 `--batched` 的 eager 对照使用不同输出目录。见 [D124 实测](../docs/开发记录.md#L1783)。

### W8A16 小批量直接投影（D125）

`CudaQwen3W8Executor` 和 `CudaQwen3W8PagedExecutor` 在构造时显式传入 `max_tokens, max_decode_rows`。2 至行上限（最多 8）条纯解码请求可共用 W8 码和 FP32 尺度。单行仍走原 GEMV，混合批、超限批和预填充沿用旧路径。使用已有的对称 I8 K128 权重，在 WSL 项目根运行：

```bash
b=build/batched-inference/d125/local-graph
w=build/single-gpu/w8-format/weights.safetensors
cmake -S . -B "$b" -DUSE_CUDA=ON -DENABLE_CUDA_GRAPH=ON -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build "$b" --parallel 8 --target test_quant_gemm_cuda test_batched_decode_cuda benchmark_batch_w8
"$b/test_quant_gemm_cuda" model/Qwen3-0.6B "$w"
"$b/test_batched_decode_cuda" model/Qwen3-0.6B --w8 "$w" --long
out=build/batched-inference/d125/local-w8
python3 -B bench/batch_decode.py "$out" --w8 --weights "$w" --binary "$b/benchmark_batch_w8"
python3 -B bench/batch_decode.py "$out" --w8 --check
```

`mode=0` 是 W8 多行 eager，`mode=1` 是同一份 W8 权重的逐行动态图。计时只覆盖连续 KV 纯解码、设备 greedy 和一次末尾同步。`w8_projections` 仅统计直接多行投影核；有 `S` 个单行步时，窗口计数应为 `(16-S) × 196`。候选的 16 次 cuBLAS 调用全部是绑定输出头，`head_rows` 必须等于有效行数。`--case b4-mixed` 可单独运行；返回码 3 时保留目录、待显卡空闲后原命令续跑。单行 eager 的延迟不能代表量化整批图。见 [D125 实测](../docs/开发记录.md#L1810)。

### W4A16-LS3 小批量直接投影（D126）

`CudaQwen3W4Executor` 和 `CudaQwen3W4PagedExecutor` 通过最后两个构造参数 `max_tokens, max_decode_rows` 显式开启多行解码。要求归档带 LS3 校准标记，K32 分组，偶数列在低半字节。旧版 max/7 与 LS3 的存储布局相同，但批量入口不接受旧版。以下命令使用已有权重，不执行转换：

```bash
b=build/batched-inference/d126/local-graph
w=build/single-gpu/w4-model/ls3/weights.safetensors
cmake -S . -B "$b" -DUSE_CUDA=ON -DENABLE_CUDA_GRAPH=ON -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build "$b" --parallel 8 --target test_quant_gemm_cuda test_batched_decode_cuda benchmark_batch_w4
"$b/test_quant_gemm_cuda" model/Qwen3-0.6B "$w" --w4
"$b/test_batched_decode_cuda" model/Qwen3-0.6B --w4 "$w" --long
"$b/test_batched_decode_cuda" model/Qwen3-0.6B --reject-max7 build/single-gpu/w4-format/weights.safetensors
out=build/batched-inference/d126/local-w4
python3 -B bench/batch_decode.py "$out" --w4 --weights "$w" --binary "$b/benchmark_batch_w4"
python3 -B bench/batch_decode.py "$out" --w4 --check
```

`mode=0` 是多行 W4-LS3 eager，`mode=1` 是同一份 LS3 权重的逐行动态图。`w4_ls3_projections` 只统计多行直接投影核。每窗 16 步，逐行图的成功启动次数等于有效解码行数。`--case b2-vary` 复测 1、2 行轮换的退化，`--case b4-mixed` 复测四行混合历史。返回码 3 表示仍有缺测，显卡空闲后用原命令续跑。不同模式或二进制使用独立目录。见 [D126 实测](../docs/开发记录.md#L1838)。

### W8 与 W4-LS3 整批图（D127）

量化图显式传入 `CudaQuantWeights` 所有者和 `CudaQwen3GraphExecutor::PositionMode::Batched`。连续入口为 `(config, owner, stream, slots, capacity, mode)`，分页入口为 `(config, owner, pages, mode)`，省略 `mode` 仍按行重放。前缀引擎的同步生成和在线队列均支持 `FlashPagedBatch` 与 `FlashPagedBatchGraph`。后者需要 Graph 构建；旧 max/7 归档不受支持。

```bash
b=build/batched-inference/d127/local-graph
cmake -S . -B "$b" -DUSE_CUDA=ON -DENABLE_CUDA_GRAPH=ON -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build "$b" --parallel 8 --target test_batch_graph_cuda test_engine_prefix_cuda benchmark_batch_w8_graph benchmark_batch_w4_graph
for fmt in w8 w4; do
  w=build/single-gpu/w8-format/weights.safetensors
  if [ "$fmt" = w4 ]; then w=build/single-gpu/w4-model/ls3/weights.safetensors; fi
  "$b/test_batch_graph_cuda" model/Qwen3-0.6B "--$fmt" "$w" --long
  "$b/test_engine_prefix_cuda" model/Qwen3-0.6B "--$fmt" "$w"
  out=build/batched-inference/d127/local-"$fmt"
  python3 -B bench/batch_decode.py "$out" "--$fmt" --batch-graph --weights "$w" --binary "$b/benchmark_batch_${fmt}_graph"
  python3 -B bench/batch_decode.py "$out" "--$fmt" --batch-graph --check
done
"$b/test_batch_graph_cuda" model/Qwen3-0.6B --reject-max7 build/single-gpu/w4-format/weights.safetensors
```

每种格式独立比较同权重、同连续 KV 的整批图（`mode=0`）和逐行动态图（`mode=1`）。`w8_captured` / `w4_ls3_captured` 是候选构造时捕获的直接多行投影核数，按每个多行桶 196 个核检查，不随 16 步重复相加。`launches` 才是窗口内成功的图启动次数。`--case b2-vary` 复测双槽轮换；返回码 3 表示仍有缺测，原命令可续跑。见 [D127 实测](../docs/开发记录.md#L1866)。

### 连续 KV 引擎的同步与在线生成（D128）

Graph 构建中设置 `DynamicGraphOptions::batch_decode = true`。`CudaQwen3DynamicGraphEngine` 的 BF16、W8 与 W4-LS3 构造入口都支持这一选项。默认 `false` 保留逐行图。`generate_batch` 与 `submit_request` / `poll` 均沿用原调度规则，纯解码 2 至 8 行向上选桶，单行使用原图，混有预填充或超过上限的批次整体回退。`replay_rows` 统计有效行，`replay_batches` 统计重放批次；仅在整批模式下，后者等于实际图启动数。

```bash
b=build/batched-inference/d128/local-graph
cmake -S . -B "$b" -DUSE_CUDA=ON -DENABLE_CUDA_GRAPH=ON -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build "$b" --parallel 8 --target test_engine_online_cuda benchmark_batch_engine
for fmt in bf16 w8 w4; do
  precision=(); weights=(); test_args=()
  if [ "$fmt" != bf16 ]; then
    w=build/single-gpu/w8-format/weights.safetensors
    if [ "$fmt" = w4 ]; then w=build/single-gpu/w4-model/ls3/weights.safetensors; fi
    precision=("--$fmt"); weights=(--weights "$w"); test_args=("--$fmt" "$w")
  fi
  "$b/test_engine_online_cuda" model/Qwen3-0.6B "${test_args[@]}"
  out=build/batched-inference/d128/local-"$fmt"
  python3 -B bench/batch_engine.py "$out" "${precision[@]}" "${weights[@]}" --binary "$b/benchmark_batch_engine"
  python3 -B bench/batch_engine.py "$out" "${precision[@]}" --check
done
```

- 在 WSL 的 Bash 中运行。`--case b4-mixed` 使用 6、128、512、2016 个输入 token，每请求生成 16 个。`--case b4-vary` 的输入为 6、128、6、512，生成预算为 16、14、12、8；在线模式在第二次 `poll()` 后才提交第四条。每个 API 内按同一计划对照两种图，不能把同步和在线的迟到负载当作同一调度。返回码 3 表示缺测，保留目录在显卡空闲时续跑。
- 每窗计入已分词请求的调度、分块预填充、解码、采样同步和结果收集，排除上传权重、独立 eager 参考、建图与结果校验。`samples` 记录每次采样回读同步成功的时间、有效采样数和这段时间内的成功启动数。没有采样的中间分块不计首 token。离线脚本按 FIFO 和 256-token 预算独立重建每次采样对应的请求。
- TTFT 从请求提交起算，截止首个采样在主机可见。TPOT 是每请求首末采样时间差除以后续 token 数。同步 E2E 截止整组返回，在线 E2E 截止完成通知；整窗 `total_ms` 包括在线 `take_result`。TTFT 是引擎内部观测值，接口不流式返回单个 token。每组按请求汇总 P50 和最近秩 P95/P99，小样本尾部分位数不代表生产保证。见 [D128 实测](../docs/开发记录.md#L1900)。

### 连续 KV 混合批分组（D130）

仅在 `CudaQwen3DynamicGraphEngine` 中同时设置 `batch_decode = true` 和 `group_mixed_decode = true` 时启用。调度批总行数不超过 8、同时包含预填充和至少 2 条解码请求时，先执行预填充，再把解码子组重放一次。`mixed_replay_batches` 和 `mixed_replay_rows` 已计入总重放批数与行数。只有 1 行解码的混合批、超过上限的混合批仍按原方式回退。原始调用、CLI、分页和前缀引擎不默认启用此策略。

```bash
b=build/batched-inference/d130/local-graph
cmake -S . -B "$b" -DUSE_CUDA=ON -DENABLE_CUDA_GRAPH=ON -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build "$b" --parallel 8 --target benchmark_batch_engine test_engine_online_cuda
for fmt in bf16 w8 w4; do
  precision=(); weights=(); test_args=()
  if [ "$fmt" != bf16 ]; then
    w=build/single-gpu/w8-format/weights.safetensors
    if [ "$fmt" = w4 ]; then w=build/single-gpu/w4-model/ls3/weights.safetensors; fi
    precision=("--$fmt"); weights=(--weights "$w"); test_args=("--$fmt" "$w")
  fi
  "$b/test_engine_online_cuda" model/Qwen3-0.6B "${test_args[@]}"
  out=build/batched-inference/d130/local-"$fmt"
  python3 -B bench/batch_engine.py "$out" --group-mixed "${precision[@]}" "${weights[@]}" --binary "$b/benchmark_batch_engine"
  python3 -B bench/batch_engine.py "$out" --group-mixed "${precision[@]}" --check
done
```

两侧的纯解码都使用整批图，仅在混合批中区别 `grouped`（模式 0）和 `fallback`（模式 1）。`mixed_batches` 和 `mixed_rows` 记录实际分组数及其中解码行数；同一步回读可能还包含预填充产生的首 token。脚本分别核对采样行数、实际启动与子组计数。D128 旧模式不带 `--group-mixed`，两种模式各用独立目录。用 `--case b4-mixed`、`--case b4-vary` 或 `--case b4-2016` 分别复测混合历史、迟到请求和长提示。返回码 3 时按原门槛续跑。见 [D130 实测](../docs/开发记录.md#L1945)。

### 冻结 D116 的独立验收（D131）

在 WSL 项目根执行。前提是保留 `build/batched-inference/baseline/` 下 D117 冻结的 `source/`、`d116/` 及两份原始清单。驱动核对 192 个源码路径、47 个参考产物和原 BF16 权重。仅有 Git 源码而没有当时的静态库时不能复现这项冻结对照；不要用当前库代替。D123 是不依赖冻结库的同构建对照。

```bash
b=build/batched-inference/d131/local-graph
out=build/batched-inference/d131/local-compare
cmake -S . -B "$b" -DUSE_CUDA=ON -DENABLE_CUDA_GRAPH=ON -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build "$b" --parallel 8 --target benchmark_batch_graph
python3 -B bench/batch_frozen.py "$out" --build "$b"
python3 -B bench/batch_frozen.py "$out" --build "$b" --resources
python3 -B bench/batch_frozen.py "$out" --check
python3 -B bench/batch_frozen.py "$out" --check --resources
```

- 同一份基准源码独立编译两次，分别链接冻结和当前 Graph 库。两进程各持有模型、连续 KV 和工作区，每次只有一侧接收窗口命令；另一侧在输入管道等待。每组预热 2 对、正式交替 8 对，16 步设备 greedy 回馈和一次末尾同步。首窗在计时外逐字节比较全部 logits 和 ID，以后各窗口均核对参考值。保留程序和链接库，`--check` 不访问 GPU。返回码 3 表示仍有缺测；同版本同目录续跑，输入变化后请换目录。
- 主要门槛为 `b4-mixed` 的 `gain_pct >= 25`，四组 `b1-*` 分别要求 `latency_pct <= 5`。只跑 `--case b4-mixed` 不能代替完整验收。逐行图每窗启动次数等于有效解码行数，候选固定 16 次。八槽不让两套 KV 同驻，吞吐对照见 D123，资源测量仍覆盖八槽。
- `--resources` 每次只驻留一个版本。`setup_ms` 为构造执行器到同步完成的墙钟耗时，包含 KV 和工作区初始化、图捕获与实例化。`explicit_peak` 是项目直接调用 `cudaMalloc` / `cudaFree` 的存活字节峰值，含权重和基准自身 I/O；`nonbench_live` 扣除基准 I/O。`device_sample_max` 是几个检查点的设备总占用最大值，含外部占用，不是进程独占峰值。`written_tokens / reserved_tokens` 只表示该混合历史窗口末的连续 KV 占用比例。详见 [D131 实测](../docs/开发记录.md#L1972)。

## 早期历史对照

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
