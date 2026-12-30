# Strata 昇腾 310P / CANN 剩余工作清单

更新：2026-12-30 ｜ 分支：`feature/huawei-ascend-cann` ｜ 代码基线：`c8790a9d21d8f216c97c38d98e2445e58e1411ae`

**下一项：完成 P0-03～08 的联调和实卡对照。当前工作区已有可选的逐 token 解码器，尚未完成真实 48 层验收。**

首个目标是让 Qwen3.8-Flash-Next 的标准 Q2_0 专家包在 310P 上连续生成正确的 token。
最终目标是接通模型加载、批量预填充、连续解码和服务，在约定的同条件实卡测试中，
Prefill 和 Decode 吞吐量分别达到 CUDA 基线的 90% 或以上。

## 0. 进度与边界

| 里程碑 | 完成条件 | 当前状态 |
| --- | --- | --- |
| M0 独立算子库 | CPU 孪生、310P1 仿真、设备编译与数值对照 | 基线已通过 |
| M1 单层 | GR + GDN/QSA + 路由专家 + 共享专家 + 残差写回，两种层均能连续运行 | 缩小双层样例已有 CPU 孪生对照；真实形状整层待实测 |
| M2 连续解码 | 真实权重、48 层、LM Head、贪心采样、跨步状态正确 | 已接通 token ID 入口；待标准包和实卡对照 |
| M3 批量预填充 | 多 token 输入和逐 token 路径的末端状态、首个生成 token 一致 | 待完成 P1-01～03 |
| M4 可用服务 | 内存预算、会话隔离、请求取消、流式生成和质量检查通过 | 待完成 P1-04～06、V-03 |
| M5 性能验收 | 指定 310P 与 CUDA 设备，多轮同负载实测，两项吞吐比均达标 | 待完成 T、V 系列 |

清单约定：`[x]` 表示已有对应证据；`[ ]` 表示待实现、待调优或待验证。完成时在条目旁补记提交、设备、命令、结果和日志位置。新增优化先做成可选路径，保留已验证的对照路径。

### 0.1 已确认的基线

- [x] `STRATA_ENABLE_CANN=ON` 可构建独立算子库与 `cann_parity`。设备对象含 19 个全局内核，主机库含 52 个不同名称的公开函数；这些数量不是整模型完成率。
- [x] CANN 8.3.RC1 CPU 孪生 12/12 通过（68.41 秒），Ascend310P1 仿真 12/12 通过（1,452.63 秒）。时间是整套测试耗时，不是推理速度。
- [x] `dav-m200` 设备目标编译、链接及符号检查通过；默认 CPU 的 `strata_kernels_cpu` 构建与 `bf16_bits_test` 通过。
- [x] `git diff --cached --check`、`tools/check_no_ggml.py --sources`、`tools/check_no_mmq.py` 对本次四个二进制/库的检查通过。
- [x] 已有基础能力：FP32、RMSNorm/L2Norm、FP16/BF16 转换、Embedding、RoPE/YaRN、BF16 与量化 GEMV、Q8_0/Q8_K、GDN 单步、QSA 基础解码、FP16 分页 KV、Router、SwiGLU、标准共享专家及 MoE 合并。接口与限制见 [docs/CANN.md](docs/CANN.md)。
- [ ] V-01：全仓 `tools/check` 已结束，退出码 1。14 步中 2 通过、9 失败、3 未运行。结果已归档；待复现失败项、与父提交同环境对照并复测。
- [ ] V-02：取得 310P 实卡、实际驱动及可用模型包，确定 CUDA 对照卡。当前环境无 `/dev/davinci0`、`/dev/davinci_manager` 或 `npu-smi`。设备构建尚未在实卡执行。

基线隔离目录：`/mnt/H/build1/strata-310p-xCV3kZ9g/qsa-iXTDY0Lf`。CPU 日志 `cpu/full.log`、仿真日志 `sim-final/test.log`、各自 `Testing/Temporary/LastTest.log`、设备构建 `npu/build.log`、全仓结果 `check-logs/check.json`。

#### 本轮增量（`c8790a9d2` 上未提交的工作区）

本轮目录 `D=/mnt/H/build1/strata-310p-xCV3kZ9g/resume-ocVK3BVO`。构建与 CTest 均为单任务。配置示例和接口见 [docs/CANN.md](docs/CANN.md)。

- `TEST_REGEX='_(runtime|decode)$' LABEL=baseline bash "$D/run.sh" cpu cfg build test`：2/2 通过，138.97 秒。这是扩充跨页用例前的结果。缩小 v3 包首步残差 `2.26214242`，第二步 `3.26262712`，均与标量参考一致。首步 GDN `0.62205505`、QSA `0.31126976`，末层共享专家 `0.07781744`，路由专家 `0.01756801`、`0.15561479` 各乘 0.5。全 CPU 路由与混合路由首步一致。
- `gr-WBIQboeT` 中的 `cpu/decode.log`、`cpu-mixed/mixed.log`、`sim-v3/focus.log`、`sim-expert/hits.log`、`sim-runtime/runtime.log` 均未记录完整的套件结果。其 `npu-decode/build.log` 和 `host/Testing/Temporary/LastTest.log` 只证明当时版本的构建和 BF16 测试。

#### V-01 全仓检查记录（`c8790a9d2`，分步日志见 `check-logs/<步骤名>.log`）

| 步骤 | 结果与排查依据 |
| --- | --- |
| `host-typecheck`、`host-build` | 通过。 |
| `cmake-cpu` | 291 通过、6 失败、5 跳过。`conversation_spill_test` 超时；`vram_guard_test` 实测 1,149.9 ns，断言要求 <1,000 ns；`amd_community_test` 和 `amd_community_test_dot_off` 行数断言失败；`dot_avx2_verify` 和 `kq_dots_avx2_test` 报非法指令。 |
| `cuda-compile` | 我在本次检查指定了 `STRATA_CHECK_CUDA_ARCHS=61-real`，预设关闭实验性 SM60，要求 ≥7.5，配置阶段即拒绝。复测编译时取消该覆盖或用支持的架构，不能据此判断 CUDA 源码是否能编译。 |
| `py-serve` | 3,260 通过、2 失败、34 跳过，随后超时。优先复现 `test_a_stream_nobody_reads_does_not_hold_the_turn`、`test_config_spec_validation_and_missing_backend_raises_opencc_error`。 |
| `py-tests`、`py-tools`、`host-test`、`snapshot`、`app-gate` | 分别在 3,603、1,203、1,803、903、903 秒时超时；逐步检查最后执行的用例和隔离环境。 |
| `docs` | 5 通过、2 失败：`docs/CAPABILITIES.md` 与生成值不符，设置登记缺 `STRATA_SUFFIX_DRAFT`。本地链接检查通过。 |
| `cmake-metal`、`hip-compile`、`py-optional` | 未运行：非 macOS、缺 ROCm/HIP SDK、隔离 Python 环境缺 torch。具体跳过原因见结果 JSON 的 `skips`。 |

复测时先用 `python tools/check --only <步骤名>` 分别定位，再做全仓检查。除已确认的配置问题外，尚未确定失败与 CANN 改动的关系。

### 0.2 真实形状与数值约束

依据 [geometry.hpp](engine/include/strata/core/geometry.hpp)。下表用于首个模型；其他模型需读取各自几何，不能将这些数字写死到通用入口。

| 模块 | 首轮必须覆盖 |
| --- | --- |
| 主干 | `n_embd=2560`、48 层、词表 248,320、`rms_eps=1e-6`；每第 4 层是 QSA（零起始 3、7、…、47） |
| GR / HC | `hc=4`、`hc_lr=320`、展平宽度 10,240；每层 Attention 与 FFN 各读写一次，输出头只读 |
| GDN | 36 层；状态 `[128,48,128]`，16 个 K 头、48 个 V 头，卷积 10,240 通道 × 4 抽头，输出 6,144 |
| QSA | 12 层；24 个 Q 头、2 个 KV 头、头宽 256、旋转前缀 64；索引器 4 头 × 128，每块 4 格，预算 2,048，实际选择宽度 `min(n_kv,2051)` |
| MoE | 每层从 512 个专家中选 10 个，路由专家和共享专家的中间宽度均为 640 |

## 1. P0：先跑通单层和完整解码

### P0-01 GR / HC 超连接

入口：[gr.hpp](engine/include/strata/kernels/gr.hpp)、[gr.cu](engine/src/kernels/cuda/gr.cu)、[gr_parity.cpp](engine/src/kernels/gr_parity.cpp)。调用：[layer.cpp](engine/src/core/layer.cpp) 的 `lm_head_mix`、`block_buffers_bytes`、`block_layer_pre`、`block_layer_post`。

- [x] 实现 `gr_workspace_init`，复用 `gr_workspace_bytes` 的仅计长模式。按 `GrWorkspace` 划分 `xn/xq/lq/gated/lo`，检查偏移、对齐、大小和溢出；token 循环内不分配内存。
- [x] BF16 Down `[320,10240]`、Up `[10240,320]`、Inject `[4,10240]`。宽行分段归约，末矩阵不足 8 行时单核逐项写并刷新缓存。
- [x] `gr_read`：四路各自加权 RMSNorm，按契约将 `xn` 和 `lo` 舍入 BF16，`lo = silu(down / hc)`，用未舍入的 `xn` 乘门控后跨流取均值。
- [x] 输出头的 `w_inject == nullptr` 分支保留 `inject`。`gr_write`：`R_out[c,d] = R[c,d] + block_out[d] * 2 * sigmoid(inject[c]/hc)`，允许原地更新。
- [x] `gr` 对照组：真实形状与小形状、非对称权重、零注入、连续两次原地/异地更新、只读输入、空 Inject、工作区不足和守卫。前次 CPU 孪生 `gr-WBIQboeT/cpu/gr.log`：真实形状 mixed 最大绝对误差 `1.19e-7`，残差 `2.38e-7`。

### P0-02 路由专家的 FP32 Scale 量化

入口：[quantize_act.hpp](engine/include/strata/kernels/quantize_act.hpp)、[quantize_act_dev.cuh](engine/include/strata/kernels/quantize_act_dev.cuh)、[quant.cpp](engine/src/kernels/cann/quant.cpp)。

- [x] `quantize_q8_0_scaled`、`swilu_quantize_q8_0_scaled` 每 32 项写一个 34 字节块及一个独立 FP32 Scale；FP32 倒数乘法、半值远离零、截断及 `[-127,127]` 限幅。
- [x] 普通 `quantize_q8_0` 保留最近偶数舍入。`x_scales` 存在时，专家输入和中间激活都使用 FP32 Scale。
- [x] `scaled` 覆盖 2,560 和 640 两种宽度、全零、正负半值、邻近舍入边界、极小数、原地 SwiGLU、非法长度。前次 CPU 孪生 `gr-WBIQboeT/cpu/scaled.log`：块字节与 Scale 逐位一致。
- [x] 640 不是 256 的倍数。共享专家和路由专家的该宽度下投影走 Q8_0；加载器拒绝不满足 Q8_K 分块的投影。

### P0-03 路由专家选择、分组执行和回填（依赖 P0-02）

入口：[s2_expert_grouped.hpp](engine/include/strata/kernels/s2_expert_grouped.hpp)、[expert.hpp](engine/include/strata/kernels/cpu/expert.hpp)、[expert_layout.hpp](engine/include/strata/kernels/cpu/expert_layout.hpp)。实际顺序见 [session.cpp](engine/src/core/session.cpp) 的 `session_capture_token`。

- [ ] 实现 `moe_hit_select`：由每层驻留表和路由 ID 生成 `slot/dst/count`。保留原始路由排名，分清专家 ID、缓存槽和输出行。
- [ ] 实现 `moe_hit_grouped_scratch_bytes`，规划 Gate/Up、量化中间值、可选 Scale 和临时输出；区分最大容量 `cap` 与设备实际 `count`。
- [ ] 实现 `moe_hit_grouped_s2`、`moe_hit_grouped_s2_dev`：从真实专家 blob 读取交错的 Gate/Up 行及其后 Down 平面。专家权重 Scale 为 FP16，与普通 SForm 的 FP32 Scale 不同。
- [ ] 执行 Gate/Up → `silu(gate)*up` → Q8_0 → Down，按 `dst_index` 回填。实现 `moe_hit_add`，确认 CPU 未命中行与 NPU 命中行各写一次，`moe_combine` 只乘一次路由权重、共享专家只加一次。
- [ ] 验收：0、1、部分、全部 10 个命中；槽位乱序、非连续目标、不同层复用槽、`count < cap`、带/不带 Scale。逐专家比较中间量和合并结果，重复运行不得残留上一 token 数据。

### P0-04 ACL 运行时与 CPU/NPU 协同（可与 P0-01～03 并行）

入口：[engine/CMakeLists.txt](engine/CMakeLists.txt)、[launch.cpp](engine/src/kernels/cann/launch.cpp)、[elementwise.hpp](engine/include/strata/kernels/elementwise.hpp)、[session.cpp](engine/src/core/session.cpp)。

- [ ] 保留独立算子模式，增加明确选择的 CANN 推理构建路径。目前 `STRATA_ENABLE_CANN` 加入算子目录后直接返回，未编译完整引擎。
- [ ] 接通 ACL 初始化、设备选择、上下文、流、事件、错误传递和逆序释放；覆盖初始化失败、重复创建/销毁、异步错误及多次请求。
- [ ] 实现权重常驻区、临时工作区、KV 池、GDN 状态和主机暂存区的预算与分配；检查字节溢出、对齐、OOM 和部分初始化回收。单 token 路径无动态分配。
- [ ] 为 `layer.cpp` 中的 CUDA 内存复制、清零、二维复制和同步提供 ACL 执行路径。特别检查 Q/Gate 半行拆分的行距以及 `step` 在每个 token 开始时的可见性。
- [ ] 为 `doorbell_publish/ring/wait`、`copy_from_mapped`、行收集/回填写入实现等价协同。先保证拷贝与事件依赖正确，再评估映射内存；不能假设 CUDA 的主机指针可直接供 AI Core 使用。
- [ ] 验收：CPU 专家结果到达后再合并，设备端结果到达后再复用缓冲区；多流、取消、超时、CPU 工作者异常和下一请求均无死锁或串数据。

### P0-05 两类完整层对照（依赖 P0-01～04）

- [ ] 对接 [layer.cpp](engine/src/core/layer.cpp) 的 `gdn_layer`、`qsa_layer`、`moe_route`、`moe_shared` 和残差读写。先走标准权重、非融合 GDN、连续索引器池、FP16 设备 KV 及 Gather + Attention。
- [ ] 显式选择已支持的后端路径。当前主干的快速选择、快速注意力、原生权重和发布内核可能调用尚未实现的符号；仅在运行时关开关不能解决链接依赖。拒绝不支持的配置并指出原因。
- [ ] 检查每层两次 GR、共享专家与路由专家的先后顺序、GDN 按 `h % h_k` 映射、GQA 按 `h / (heads/kv)` 映射，二者不可混用。
- [ ] 验收：至少连续执行一层 GDN 和一层 QSA，各自跨两次以上更新；再串联层 0～3，比较每层残差、卷积历史、完整递推状态、KV、索引 ID、路由 ID、专家输出和最终隐藏向量。

### P0-06 模型加载与内存预算（依赖 P0-04）

- [ ] 对接现有模型几何、权重表和专家布局。先支持一个明确版本的标准包；记录文件校验值、量化类型、分片、词表、上下文和所需内存。
- [ ] 校验 Embedding、GR、GDN、QSA、Router、共享专家、路由专家和输出头的形状、偏移、Scale、可选 Offset、码本及 `act_kind`；加载前明确报告缺失或不支持的权重。
- [ ] 为目标实卡估算固定权重、专家槽、上下文、各层状态及临时区峰值，确定驻留/卸载计划。分别测试小型固定样例和真实模型，验证分片边界、损坏元数据、容量不足及重载。

### P0-07 输出头、采样与首个 token（依赖 P0-05、06）

- [ ] 接通 `embed_row`、`lm_head_mix` 和 `lm_head`。复用已有标准 Embedding、Q8_K 与量化 GEMV；验证输出头无 Inject、真实词表 248,320 行、最后一行与分块边界。
- [ ] 依据 [sampler.hpp](engine/include/strata/kernels/sampler.hpp) 和 [sampler_parity.cpp](engine/src/kernels/sampler_parity.cpp) 实现贪心 `sample_tokens`，验证等分时的 ID、极低温度、EOS 和多行输入。多核 Argmax 需确定性合并。
- [ ] 验收：同一权重、相同提示 token 下，检查 48 层输出、最终 logits 误差、排名与首个 token；首次分歧定位至层和中间张量。

### P0-08 连续解码与会话状态（依赖 P0-07）

- [ ] 接通逐 token 会话循环。每步更新 `pos/n_kv/n_bid/width`，保证 GDN 状态、原始索引尾部、移动备用行和页表对应同一序列。初版可直接按流启动内核。
- [ ] 用固定提示先逐 token 处理输入，作为批量 Prefill 的对照。覆盖 1、3、4、5、2,048、2,051、2,052 等长度及跨页生成，验证分段输入与一次输入的状态一致。
- [ ] 验收：连续生成、EOS、最大长度、取消后复用、会话重置及两会话交错执行；检查首个分歧 token、缓存越界、内存增长和残留状态。

## 2. P1：批量预填充、上下文与服务

### P1-01 Cube GEMM 与批量投影（依赖 P0-04，可提前做微基准）

入口：[prefill/kernels.hpp](engine/include/strata/prefill/kernels.hpp)、[gemm.cu](engine/src/prefill/gemm.cu)、[prefill.cpp](engine/src/prefill/prefill.cpp)。

- [ ] 核对 `dav-m200` 实际支持的 Cube 输入、累加精度和布局。先建立 FP16 矩阵分块基线，再评估 BF16 转换与 INT8 方案，各自验证数值，不能把格式转换当作等价计算。
- [ ] 覆盖批量 BF16 权重投影、S2/S4/S8 与 IQ4NL 权重分块解码、Scale/Offset 和跨组尾块。减少整矩阵反量化回写，验证实际模型长宽及非整 tile 行数。
- [ ] 补齐 FP32 激活 × BF16 权重的 `bf16_gemv_fp32_mmvf`、多列/多 token 入口所需语义；对比现有 BF16 激活路径的舍入差异。根据实测选择 GEMV/GEMM 切换点。

### P1-02 批量 GR、GDN、QSA 与 MoE（依赖 P0-05、P1-01）

- [ ] GR：`gr_read_multi`、`gr_write_multi`，按 token 独立工作区，验证批量与单步等价。
- [ ] GDN：`gdn_gates`、`gdn_conv`、`gdn_recurrence` 和分块递推。验证不同 chunk 划分、短尾、跨块历史与最终完整状态，不能只比最后一行输出。
- [ ] QSA：批量索引器更新、逐查询因果掩码、分块 Top-K、`qsa_prompt_attn_batch` 及门控。只允许看到该查询已完成的块及其可见尾部，扰动未来 token 后早期输出必须不变。
- [ ] MoE：按专家分桶、前缀和、重排、`moe_grouped_s2`、`shared_expert_multi`、反排和加权归并。覆盖同专家多 token、空分组、稀疏命中和跨批次槽复用。

### P1-03 Prefill → Decode 交接（依赖 P0-08、P1-02）

- [ ] 统一批量输入的 Embedding、位置、分块调度、工作区上界及末行 LM Head；按剩余内存设置 chunk 上限。
- [ ] 比较逐 token、整段和多种分块输入后的全部层状态与后续生成序列。覆盖块/页边界、末块不足、长提示和续写；记录首 token 延迟及峰值内存。

### P1-04 快速选择、直接分页注意力与长上下文

入口：[qsa_select.hpp](engine/include/strata/kernels/qsa_select.hpp)、[qsa_decode_attn.hpp](engine/include/strata/kernels/qsa_decode_attn.hpp)、[indexer.cpp](engine/src/kernels/cann/indexer.cpp)。

- [ ] 实现 `qsa_block_scores`、`qsa_block_scores_paged`、`qsa_block_topk`。按块所含单元数计预算，处理最后部分入选的块；保留逐头 ReLU、可选偏置、未完整尾部 `+1e9`、低 ID 优先及升序输出。
- [ ] 支持共享索引池的页映射与容量检查。完整块走物理页；尾部直接读 `dead`。核对 `pos_base + 块首位置`、YaRN 第零行、负页号及重复页。
- [ ] 实现 `qsa_decode_attn_step/batch` 和分片/合并：按页直接读取 K/V，复用同 KV 头的数据，用分块最大值、指数和、加权值做稳定在线 Softmax。与现有 Gather 路径逐头对照。
- [ ] 当前索引/选择上限 32,768 格、Attention 容量上限 8,192 个入选格。先测 32,767/32,768/超限，再用分块扫描扩展上下文；禁止只提高常量造成 UB 溢出或静默截断。

### P1-05 压缩 KV、主机流式缓存与专家缓存

- [ ] 先实现 INT8 KV 的 `kv_append_q8_step/steps`、`kv_gather_q8_step`、Scale 和可选旋转，再评估 Q4、K8V4、BF16。FP8 单独评估设备支持和转换代价。
- [ ] 实现 [kv_stream.hpp](engine/include/strata/kernels/kv_stream.hpp) 的主机镜像、驻留表、缺页解析、换入和回收。当前负页会跳过访问；正式路径必须在消费前解析缺页，不能读取旧 scratch。
- [ ] 管理专家槽的分层映射、预取和淘汰，协调 CPU 未命中计算与 NPU 命中执行。记录命中率、传输字节和等待时间；测试极小缓存、反复逐出和会话恢复。
- [ ] 验收：非恒等页表、跨页、长上下文、取消/回滚及缓存恢复。逐格式报告内存节省、质量差异、Prefill 和 Decode 代价。

### P1-06 完整采样与服务接入（依赖 P0-08、P1-03）

- [ ] 增加 Temperature、Top-K、Top-P、Min-P、重复惩罚、随机种子、历史窗口与多会话 `sample_tokens_slots`，按现有采样顺序对照固定输入和随机分布。
- [ ] 接通引擎启动、模型及设备选择、上下文预算、生成停止、流式输出与 `terminal/serve`。对不支持的模型、量化和硬件给出可定位的错误。
- [ ] 验收：命令行和服务端同输入贪心输出一致；流式/非流式、并发隔离、断连取消、重复请求、错误恢复和正常退出均通过。记录真实可运行命令后再更新用户安装说明。

## 3. T：已移植算子的实卡调优队列

以下为源码分析得到的候选项，**没有实卡瓶颈排序或收益结论**。先采集每层耗时、调用次数、GM 读写、核利用率和等待时间，再按端到端占比排期。

| 编号 | 待调优位置 | 当前限制与实验 | 必须保留的对照 |
| --- | --- | --- | --- |
| T-01 | `cann/launch.cpp` | `cores()` 固定最多 8 核；按实际芯片、形状、行数和 UB 占用调度，检查单核特例 | 相同输入下核数变化不影响 ID 和守卫 |
| T-02 | 各 `TQue` / DMA | 评估双缓冲和 MTE2、Vector/Cube、MTE3 重叠；核算最大形状 UB，保留 32 字节对齐及重叠写屏障 | 单缓冲基线、短尾、标量缓存可见性 |
| T-03 | `cann/quant.cpp` | 量化 GEMV 当前逐行展开为 FP32；尝试复用激活、分块解包、整数组内点积、Scale/Offset 后处理 | S2/S4/S8、IQ4NL、Q8_0/Q8_K 与 640/2560/6144/8192 宽度 |
| T-04 | `cann/projection.cpp` | BF16 投影与共享门控：减少展开和标量归约，评估多行并行、成对投影、宽行分段 | BF16 舍入、单/双投影、GR 宽行与 4 行 Inject |
| T-05 | `cann/gdn.cpp`、`fp32.cpp` | 评估 `fused_gdn_conv_l2`、`fused_gdn_ab`、`fused_gdn_step_norm`，减少索引构造、状态搬运和中间写回 | 两步及长序列的完整历史、状态、门控与输出 |
| T-06 | `cann/indexer.cpp` | 当前 Top-K 单核四轮直方图及标量扫描；尝试向量化、按块计数、多核局部选择与确定性归并 | 全并列、边界并列、±0、NaN、无穷值、升序唯一 ID |
| T-07 | `cann/attention.cpp` | 对比先 Gather 与直接分页、Split-K、在线 Softmax、门控后立即量化；测不同选择长度和 KV 头复用 | 空选择、单格、非整块、非恒等页表、可选概率输出 |
| T-08 | `cann/attention.cpp` Router | 当前重复 `ReduceMax`；评估分层候选选择和 Router 投影融合。保留极小概率与相邻浮点数处理 | 512 选 10、2,048 专家、并列 ID、归一化权重及近边界翻转率 |
| T-09 | 共享/路由专家 | 合并 Gate/Up 权重读取、SwiGLU 与量化、Down 与标量门控、MoE 合并与残差写回 | 标准路径先补真实 2560×640；当前共享专家组合测试为 256×32 |
| T-10 | `cann/rows.cpp`、`fp32.cpp` | 向量化 Embedding 解包、优化 RMS/L2 归约、融合 RMSNorm + RoPE、KV 转换 + 写入 | 只读输入、原地操作、非整 tile、YaRN 与极端数值 |
| T-11 | `gr.hpp`、`fused_gr.hpp` | 完成 `fused_gr_read`，尝试残差写回与下次读入归一化融合；单独检查最后一层输出物化 | 与 P0-01 非融合结果逐层比较 |
| T-12 | 会话执行 | 评估流并发、事件复用、减少主机同步和可重放执行；设备 `step` 每次更新，避免冻结位置和长度 | 连续解码、跨块前后、不同会话和取消恢复 |

## 4. P2：基线之后的扩展

- [ ] 原生权重：按目标模型包增加原生 Embedding、IQ2_XS/IQ3_XXS 等专家格式、原生量化投影和原生共享专家。逐类型记录权重布局、激活契约、精度和内存；不照搬 CUDA 专属指令或硬件开关。
- [ ] 其他投影入口：核对 `s_gemv`、`s_gemv_split(_async)`、`s2_gemv_fast/quads`、`s_gemv_pair_silu` 的真实调用，按需要支持 FP16 激活与融合变体。没有调用方的硬件专用变体不计入首版阻塞项。
- [ ] MTP / 推测解码：接通草稿、批量验证、接受/拒绝、采样及 GDN/KV/索引器状态回滚；覆盖全接受、首项拒绝、中途拒绝、EOS 和会话复用。
- [ ] 上下文复用与部署：前缀缓存、保存/恢复、并发槽、长上下文与多卡分配按实卡容量和运行需求逐项实现；其他模型族、视觉输入和多维 RoPE 单独立项验证。

## 5. V：回归、质量与性能验收

### 每批修改的最小验证

- [ ] 将新组加入 [CMakeLists.txt](engine/src/kernels/cann/CMakeLists.txt) 和 [cann_parity.cpp](engine/tests/kernels/cann_parity.cpp)。保留现有 `fp32/rows/projection/gdn/quant/gemv/attention/router/kv/indexer/topk/shared` 十二组。
- [ ] 先跑受影响分组，再对最终代码跑 CPU 孪生、Ascend310P1 全套 CTest；独立构建 `npu`，检查 `--cce-aicore-arch=dav-m200`、设备入口及主机链接。离线 stub 只用于离线构建和仿真。
- [ ] 每组覆盖真实形状、分块尾部、空输入、非法形状、只读输入与守卫。编码/索引/离散 ID 做逐位检查；浮点结果记录容差、最大误差、首次差异和输入。仿真耗时不得外推实卡性能。
- [ ] 执行默认 CPU 构建和 `bf16_bits_test`；检查新增源文件已纳入差异。执行 `git diff --check`、`git diff --cached --check`、`python3 -B tools/check_no_ggml.py --sources`、`python3 -B tools/check_no_mmq.py <实际二进制或库>`。合并前跑 `python tools/check`，记录所有未覆盖后端。

### V-03 质量与一致性（依赖 M2、M3 和实卡）

- [ ] 固定模型包、量化、提示 token、种子与采样参数，保存 CUDA 和 CANN 的逐层结果。重点检查 GR、GDN 状态、索引边界、路由 ID、专家输出、logits 和首个分歧 token。
- [ ] 按仓库约定运行可用的 `terminal/tools/quant_quality.py run --gpu-experts auto`、`terminal/tools/force_check.py gate` 中性文本验证或 454 题配对套件。确认工具确实调用目标后端；`inconclusive` 不能记为通过。
- [ ] 独立验证贪心生成与推测解码无损一致性。压缩 KV、原生格式和融合优化分别对比相同配置的已验证基线，不能只看一条生成文本。

### V-04 性能目标（依赖 M2、M3、V-02、V-03）

- [ ] 先填基线：310P 具体型号/卡数/显存、CUDA 对照型号/卡数/显存、CPU/RAM、驱动、CANN/CUDA 版本、编译参数、双方完整提交 SHA、模型包校验值。
- [ ] 固定相同模型、量化、输入和输出 token 数、批量、上下文、采样、缓存冷热、专家驻留与卸载策略；记录不可对齐的差异。分别测短/长提示和持续生成，明确计时边界。
- [ ] 同日预热后多轮 ABBA 交替测试，保存每轮原始日志、吞吐中位数、波动、首 token 延迟、每 token 延迟和峰值内存。每次只改变一个优化因素，记录回退项。
- [ ] 分别计算 `Prefill 比值 = 310P 输入 tok/s ÷ CUDA 输入 tok/s`、`Decode 比值 = 310P 输出 tok/s ÷ CUDA 输出 tok/s`。约定负载上两项均 ≥0.90 且质量通过，才标记达标；不可用平均值抵消单项不足。

| 负载 / 输入×输出 / 批量 | CUDA Prefill | 310P Prefill | 比值 | CUDA Decode | 310P Decode | 比值 | 质量与日志 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 短提示（待约定） | — | — | — | — | — | — | 待实测 |
| 长提示（待约定） | — | — | — | — | — | — | 待实测 |
| 持续生成（待约定） | — | — | — | — | — | — | 待实测 |
