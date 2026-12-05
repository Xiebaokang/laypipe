# LayPipe：对称式 Layout × Pipeline 联合编译与调优系统

**LayPipe** 是一个面向 NVIDIA Hopper（`sm_90a`，可扩展至 Ampere / Blackwell）的**洁净室对称联合编译与灰盒调优系统**。它不再采用传统编译器中“Layout 先于 Pipeline（Triton）”或“Pipeline 先于 Layout（TileLang / OverlapPlaner）”的单向顺序流水线，而是通过 **扩展 $\mathbb{F}_2$ 布局代数 + 有界置换传播（BPP）+ 对称 JointIR + 灰盒贝叶斯优化 + 零侵入 C++ TIR 插件**，在零算子特例、上游 TileLang 零源码改动（`TILELANG_DIRTY = 0`）的前提下，同时一等优化**张量内存布局 / 存储域**与**软件流水线 / Hopper Warp Specialization / 异步 WGMMA 调度**。

> **核心实测成绩（NVIDIA H100 PCIe 80GB，同源码、同 `(BM, BN, BK, threads)` 最强 vs 最强，Cold-L2 + 95% CI）**：
> - **对比 `TileLang-Best`（最优 Tile+WG，默认编译器）**：12 个真实算子中 **11 胜 1 平**（最高 **`1.67×`**，9 个结构耦合算子几何平均 **`1.28×`**）；
> - **对比 `TileLang-Oracle`（最优 Tile+WG + 最优 `num_stages`）**：全部 **9 个存在布局/作用域/WS/多 GEMM 耦合的算子稳定胜出（`1.05×–1.66×`，95% CI 非重叠）**，3 个无冲突单 GEMM/卷积对照组精确 **`1.00×`** 零回退；
> - **对比 `Triton-Best`（3.7.1 Hopper TMA + Warp Specialization）**：在全部 Attention / GQA / FP8 FA3 / DeepSeek MLA / W4A16 / FusedMoE / Mamba-2 Scan 上以 **`1.04×–1.48×`** 全面领先；
> - **工程可靠性**：56/56 单元与端到端测试全绿，`compute-sanitizer --tool memcheck` 覆盖 18 个 GPU Kernel 家族 **0 错误**。

---

## 一、系统开发前的前置实证：性能机会藏在哪里？

在动手编写 LayPipe 之前，我们在 H100 上设计并完成了 4 组隔离物理实验（`Exp 1–4`），对 Triton 3.x 与 TileLang 的编译管线进行了源码级剖析。前置实验暴露了单向顺序编译器无法绕过的**四条底层物理守恒律与六类明确的性能突破口**：

![系统开发前 H100 前置实证：Exp 1–4 双向物理耦合与单向优化陷阱](docs/figures/fig1_predev_coupling_evidence.png)

### 1.1 前置实验发现的 6 大真实性能突破口

| 编号 | 前置实证 / 现象 | H100 实测数据 | 揭示的编译器瓶颈与优化机会 |
|---|---|---|---|
| **P1** | **Exp 4：纯置换 × 流水线 4×4 物理鞍点**<br>（BF16 Gated GEMM，全程 `0 spill`） | `s=1` 时 `Prop_X_HBM (295.1 µs)` 最优；但 `s=3` 时 `Prop_X_HBM` 寄存器飙升至 `194r` 跌至 `1 CTA/SM (339.6 µs)`，而 **`Prop_G_SMEM (154.7 µs, 126r, 114 KiB, 2 CTA/SM)`** 成为全局最优 | **单向顺序搜索必败**：`Order A (Layout→Pipe)` 锁定 `Prop_X_HBM` 停在 `216.0 µs`（**损失 `39.7%`**）；`Order B (Pipe→Layout)` 从默认布局起步停在 `295.1 µs`（**损失 `90.5%`**） |
| **P2** | **Exp 1A / 1B：流水深度支配传播停止点并翻转方向** | Exp 1A（`s=3`）：单级思维 `StopAtLoad (114.8 µs)` 比 `SMEM Bridge (39.6 µs)` 慢 **`2.90×`**；Exp 1B（Matched Filter）：`s=1` 时 `signal_packed` 胜出，到 `s=3` 反被 `template_packed` 击败 **`1.44×`** | 多级异步流水（$d \ge 2$）摊销了 SMEM 固定过路税，若硬件支持 `LDSM.T` 可免费吸收转置；反之对寄存器已对齐的轻量循环强开异步流水会额外引入 `BAR.SYNC` |
| **P3** | **Exp 2A / 2B：227 KiB SMEM 容量墙与扇出阻断异步拷贝** | W8A16 `s=4` 带 SMEM Scale 占 `235,520 B > 232,448 B` 启动失败，零 SMEM Scale (`229,376 B`) 独活；FP8 MLA 多消费者扇出导致 Triton `AssignLatencies` 静默令 `cp.async=0`，全线停滞 `143.9 µs`，解耦后 `s=4` 降至 **`91.1 µs`（`1.58×`）** | 流水深度 $d$ 会把片上缓冲按 $d$ 倍放大；多消费者扇出冲突必须在联合构造阶段显式解耦，不能靠后置补丁挽救 |
| **P4** | **Exp 3A / 3B：RS vs SS 寄存器-SMEM 跷跷板反转** | FP8 FA3 `HD256` 串行时 `RS (693 µs)` 快于 `SS (1179 µs)` **`+67.1%`**；开启 `WS + setmaxnreg` 后 **`SS+reg (590.2 µs)`** 反超最优 `RS (616.7 µs)`，且 `RS+reg` 溢出恶化至 `749.6 µs` | 寄存器分配（`RS` vs `SS`）与 Hopper `setmaxnreg` 强耦合，且原生 TileLang 在 FP8 `wgmma_rs` 上直接 `LOG(FATAL)` 崩溃 |
| **P5** | **亚字节量化与 GMEM→Fragment 双向 Scope 错配** | TileLang 对 4-bit 反量化权重只能走 SMEM（`wgmma_ss`）且标量化 `int4→fp16`；官方 `FusedMoE` 将 `input_buf` 写在 `local.fragment` 阻断 Hopper TMA 与 WS | 同一套双向对称 `RS ↔ SS` Scope 迁移机制既能 `SS→RS` 消除反量化 SMEM 往返（配合代数对偶与 `half2` SIMD），又能 `RS→SS` 为 `GMEM→frag` 解锁 TMA 与 WS |
| **P6** | **Hopper Auto-WS 盲目开启 & Consumer 内部串行等待** | TileLang 只要 `num_stages ≥ 2` 就强开 Auto-WS，导致短循环（Mamba-2、MLA）寄存器飙至 `240r` 压垮并发；而在 FA3/GQA 开启 WS 后，Consumer WG 内 `G2(k)` 与 `Softmax(k+1)` 依然串行等待 | 需要将 **`num_stages` 与 WS 开关正交解耦**，并在 Post-WS Consumer 内部做通用的 **Async WGMMA 循环旋转（`wg_wait=-1/1`）** 压榨 Tensor Core 与 SFU 并行度 |

---

## 二、LayPipe 系统整体设计与核心机制

基于上述前置实证，LayPipe 采用**五层对称洁净室架构**，让计算布局 `NodeState(u)`、张量载体 `CarrierSpec(e)`（统一表达传播停止点、存储域与环形槽数 $d_e$）和执行拓扑 `ScheduleTopology` 成为平等的一等公民：

![LayPipe 五层对称式 Layout × Pipeline 联合编译与灰盒调优架构](docs/figures/fig2_laypipe_architecture.png)

### 2.1 五层模块与代码索引

| 架构层级 | 核心模块路径 | 职责与核心创新 |
|---|---|---|
| **Layer 1：零特例 TIR 数据流提取** | [laypipe/ir/tir_extractor.py](laypipe/ir/tir_extractor.py)<br>[laypipe/ir/joint_plan.py](laypipe/ir/joint_plan.py) | 自动从任意 TileLang `PrimFunc` 抽取 `TileFlowGraph`；精准区分循环内外边（防止循环不变 `Q_shared` 被按 $d$ 倍错算）；按通用 Hopper 硬件契约对称标记两类 `Relocatable` 边（`elem/cast/reduce/dequant → WGMMA` 与 `load(GMEM→frag) → WGMMA`）以及多消费者 `FanOut` 边 |
| **Layer 2：扩展 $\mathbb{F}_2$ 代数与有界置换传播** | [laypipe/algebra/](laypipe/algebra/)<br>[laypipe/bpp/](laypipe/bpp/) | 引入亚字节位 $b_{-1}$ 与非 2 幂外步长混合矩阵，统一推导 BF16/FP8/INT4 Marlin（$A_{\text{marlin}} = M_{\text{ldmatrix}} M_{\text{dst}}^{-1}$）与 MoE `stride=90` Scale；以 Anchor-First 128-bit 初始化替代 TileLang 遇冲突即崩溃的 BFS 推断；分级拷贝吸收探测器量化 `TMA / cp.async / LDSM.T / LOP3 / Bank Conflict` 跌级代价，并内置下游 `Store Coalescing` 闭合回退保护 |
| **Layer 3：对称联合构造与物理校验** | [laypipe/schedule/ws_constructor.py](laypipe/schedule/ws_constructor.py)<br>[laypipe/schedule/verifier.py](laypipe/schedule/verifier.py) | 正交解耦 `num_stages` 与 Hopper WS（支持 `single_wg`、`ws_1cons`、`ws_2cons`、`ws_3cons` 独立组合）；联合枚举 `RS↔SS`、`d`、`setmaxnreg` 与 `Post-WS AsyncWG`；`UnifiedVerifier` 强制拦截 `227 KiB` SMEM 超限、`128r` 2-CTA 悬崖、寄存器预算超标与死锁 |
| **Layer 4：三阶段多保真灰盒调优** | [csrc/maxplus_pruner.cc](csrc/maxplus_pruner.cc)<br>[laypipe/tuner/ptxas_gate.py](laypipe/tuner/ptxas_gate.py)<br>[laypipe/tuner/graybox_bo.py](laypipe/tuner/graybox_bo.py) | **Stage 1**：C++17 6-Regime 区间 Max-Plus（MCM）$\varepsilon$-帕累托剪枝，消除固定 $\tau_{\text{tma}}$ 误杀；**Stage 2**：并行 `ptxas`-First 闸门，零 GPU 运行前淘汰 `STACK > 0` 与 CTA 并发跌落；**Stage 3**：在线标定 Matern-5/2 ARD 灰盒 BO + 10 类对称耦合变异，并支持 `(BM, BN, BK)` 联合搜索 |
| **Layer 5：确定性零侵入 C++ Lowering** | [csrc/tilelang_passes/deterministic_lower.cc](csrc/tilelang_passes/deterministic_lower.cc)<br>[laypipe/backends/backend_tilelang.py](laypipe/backends/backend_tilelang.py)<br>[laypipe/_ffi.py](laypipe/_ffi.py) | 作为独立共享库插件挂载，上游 `tilelang` 零改动（`TILELANG_DIRTY=0`）：<br>① **对称 `RS↔SS` Scope 迁移 & 精准 Swizzle 注入**；<br>② **代数 GEMM 对偶**（$C^T = B^T A^T$ 将右侧反量化操作数转入 `wgmma_rs`）+ 注册 `tirx.reinterpret` `TVectorizable=True` 解锁 `half2` SIMD（零 `vec=2` 告警）；<br>③ **$\mathbb{F}_2$ 配对置换 Pass**（安全救活原生崩溃的 Hopper FP8 FA3 `wgmma_rs`）；<br>④ **`if/else` 分支异构 SMEM 自动克隆 Pass**；<br>⑤ **`ApplyPostWSAsyncWgmmaSchedulePass`**（利用上游 `ProducerConsumerWarpSpecialized` 幂等性，在 Post-WS Consumer 侧执行 `FoldZeroFill` + `wg_wait=-1/1` 循环旋转并带 `if (N>=2)` Causal 动态保护）；<br>⑥ **Dual Codegen**：同时输出位级精确 `main_kernel` 与静态权重 `repack_kernel`（另含独立 PTX Backend B） |

---

## 三、零偏置「最强 vs 最强」实验是如何对齐与实现的？

为了彻底杜绝“基线参数没调好导致加速比虚高”的评测水分，[strongest_vs_strongest_bench.py](laypipe/bench/strongest_vs_strongest_bench.py) 与 [fill_triton_baselines.py](laypipe/bench/fill_triton_baselines.py) 严格执行**程序员前端参数 vs 编译器后端决策的完全隔离协议**：

| 评测维度 | 对齐标准与具体实现方式 |
|---|---|
| **1. 算子来源与源码一致性** | 全部 12 个算子直接取自 `OverlapPlaner/tune/operators/` 与官方 `tilelang/examples/`（涵盖 Attention/GQA/FP8 FA3/MLA、反量化 W4A16、FusedMoE、Mamba-2 SSD 与单 GEMM/Conv2D 对照组）。**TileLang 与 LayPipe 输入完全相同的 `PrimFunc` 源码**，不对 LayPipe 做任何源码级特写 |
| **2. 前端参数空间对齐（零偏置）** | 编写 Kernel 时需程序员决定的 **Tile Size `(BM, BN, BK)` 与 Consumer 线程数 `threads`**，在 **TileLang 与 LayPipe 上扫描完全一致的候选网格**；Triton 3.7.1 同样扫描其完整的 `(BM, BN, BK, num_warps, num_stages, warp_specialize)` 网格 |
| **3. 三大强基线并列对照** | • **`TileLang-Best`（默认编译器）**：在完整 `(BM, BN, BK, threads)` 网格内选出最强 TileLang Kernel，**Layout 与 Pipeline（默认 `num_stages` + 自动 WS）完全交给 TileLang 自身编译器决定**；<br>• **`TileLang-Oracle`（+最优 `num_stages`）**：在完整 `(BM, BN, BK, threads)` 之上再扫描 `num_stages ∈ {1,2,3,4}`，构成最严苛的 TileLang 上限；<br>• **`Triton-Best`（3.7.1 Hopper TMA+WS）**：直接对齐并复用 `OverlapPlaner/tune/operators/triton/` 的 Hopper `tl.make_tensor_descriptor`（TMA）与 `tl.range(..., warp_specialize=True/False)` 实现，补齐全部 12/12 个算子零缺失 |
| **4. 计时与正确性硬审计** | • 每个算子的 4 个最终胜出者在同一进程内执行 **3 独立随机种子 × 乱序交错 Cold-L2 CUDA Graph** 重放 + **1000 次 Bootstrap 95% 置信区间**；<br>• 所有候选在入围前必须通过与 PyTorch Reference 的严格数值精度校验；<br>• 全套 18 个 GPU Kernel 家族通过 `compute-sanitizer --tool memcheck`（`ERROR SUMMARY: 0 errors`） |

---

## 四、H100 实测结果对比与性能来源深度剖析

### 4.1 12 个算子「最强 vs 最强」绝对吞吐与净加速比（柱状图）

![12 个真实算子 H100 最强 vs 最强绝对吞吐对比](docs/figures/fig3_strongest_tflops.png)

![LayPipe 相对三大最强基线的纯编译器净加速比汇总](docs/figures/fig4_speedup_summary.png)

### 4.2 12 算子完整数据表（数据文件：[strongest_12ops_h100.json](docs/strongest_12ops_h100.json)）

| 算子 | 规模 | `TL-Best` (最优Tile, 默认编译器) | `TL-Oracle` (+最优 `d`) | `Triton-Best` (3.7.1 TMA+WS) | **`LayPipe-Best`** | vs `TL-Best` | **vs `TL-Oracle` (95% CI)** | vs `Triton` | MaxErr |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FusedMoE Gate+Up+SiLU** | `2048³` (2-GEMM) | `209.9 TF` (`64×128×64 d=1`) | `211.9 TF` (`64×128×64 d=2`) | `339.5 TF` (TMA+WS) | **`351.4 TF`** (`RS→SS 128×128×64 d=4 ws_2cons`) | **`1.67×`** | **`1.66×`** `[1.65–1.66]` | **`1.04×`** | `0.0308` |
| **W4A16 Quantized Linear** | `2048³` | `110.0 TF` (`128×128×64 d=2`) | `110.4 TF` (`128×128×64 d=2`) | `125.1 TF` (`128×128×64 w8 s3`) | **`180.5 TF`** (`DualRS 64×64×64 d=3 single_wg`) | **`1.64×`** | **`1.63×`** `[1.63–1.64]` | **`1.44×`** | `0.0000` |
| **Mamba-2 `chunk_state`** | `B4 H80 S4096 C256` | `92.4 TF` (`64×128×64 d=2`) | `98.8 TF` (`64×128×64 d=4`) | `133.9 TF` (`64×128×64 w4 s2`) | **`125.7 TF`** (`64×128×64 d=3 single_wg`) | **`1.36×`** | **`1.28×`** `[1.27–1.28]` | `0.94×` | `0.0000` |
| **Mamba-2 `chunk_scan`** | `B4 H80 S4096 C256` | `88.2 TF` (`64×64×64 d=2`) | `88.7 TF` (`64×64×64 d=2`) | `80.9 TF` (`128×64×64 w4 s3`) | **`110.7 TF`** (`64×64×64 d=2 single_wg`) | **`1.26×`** | **`1.26×`** `[1.21–1.26]` | **`1.37×`** | `0.0000` |
| **FP8 FA3 D=128** *(原生RS崩溃)* | `B4 H32 S2048 D128` | `463.9 TF` (`SS 128×256 d=2`) | `501.5 TF` (`SS 128×256 d=1`) | `514.1 TF` (TMA+WS) | **`562.1 TF`** (`F2-RS 128×256 d=2 ws_2cons`) | **`1.21×`** | **`1.13×`** `[1.12–1.13]` | **`1.09×`** | `0.0017` |
| **DeepSeek FP8-KV MLA** | `B64 H128 S2048 D512+64` | `111.5 TF` (`H64×N32 d=2`) | `110.9 TF` (`H64×N64 d=1`) | `117.7 TF` | **`122.7 TF`** (`H64×N64 d=2 single_wg`) | **`1.10×`** | **`1.11×`** `[1.10–1.11]` | **`1.04×`** | `0.0000` |
| **GQA Forward** | `B1 H32 G8 S4096 D128` | `388.0 TF` (`128×128 d=2`) | `420.0 TF` (`128×256 d=1`) | `350.5 TF` (TMA+WS) | **`453.5 TF`** (`128×128 d=2 ws_2cons async_wg`) | **`1.17×`** | **`1.09×`** `[1.04–1.11]` | **`1.29×`** | `0.0000` |
| **FP16 FA3 D=128** | `B4 H32 S2048 D128` | `354.2 TF` (`128×128 d=2`) | `377.6 TF` (`128×256 d=1`) | `343.7 TF` (TMA+WS) | **`404.0 TF`** (`128×128 d=2 ws_2cons async_wg`) | **`1.14×`** | **`1.07×`** `[1.04–1.07]` | **`1.18×`** | `0.0000` |
| **FP16 FA3 D=256** | `B4 H32 S2048 D256` | `352.1 TF` (`128×64 d=2`) | `397.7 TF` (`128×128 d=1`) | `282.9 TF` (TMA+WS) | **`419.9 TF`** (`128×64 d=2 ws_2cons async_wg`) | **`1.19×`** | **`1.05×`** `[1.05–1.05]` | **`1.48×`** | `0.0000` |
| **Dense FP16 GEMM** *(对照)* | `4096³` | `329.0 TF` (`256×128×64 d=2`) | `370.9 TF` (`128×256×64 d=3`) | `405.3 TF` *(L2 swizzle)* | **`370.7 TF`** (`128×256×64 d=3 ws_2cons`) | `1.13×` | **`1.00×`** `[1.00–1.00]` | `0.91×` | `0.0000` |
| **Hopper FP8 GEMM** *(对照)* | `4096³ e4m3fn` | `765.3 TF` (`128×256×128 d=2`) | `798.0 TF` (`128×256×128 d=3`) | `894.6 TF` *(L2 swizzle)* | **`797.1 TF`** (`128×256×128 d=3 ws_2cons`) | `1.04×` | **`1.00×`** `[1.00–1.00]` | `0.89×` | `0.0000` |
| **Conv2D Im2Col TMA** *(对照)* | `N128 C128 64² F128 3×3` | `327.3 TF` (`256×128×64 d=3`) | `329.0 TF` (`256×128×64 d=4`) | `358.2 TF` (`128×128×64 w4 s2`) | **`327.0 TF`** (`256×128×64 d=4 ws_2cons`) | `1.00×` | **`1.00×`** `[1.00–1.00]` | `0.91×` | `0.0078` |

*(另附纯访存阴性对照组：`RMSNorm Split-K` `1.00× @ 2724 GB/s`、`Split-K GEMV` `1.00× @ 1284 GB/s`，LayPipe 自动退化为 `No-op`，零负作用。)*

### 4.3 6 大算子家族因果逐项消融：性能来源精确归因

![6 大算子家族 H100 因果逐项消融](docs/figures/fig5_causal_ablation.png)

综合「最强 vs 最强」与「6 家族逐项消融」，LayPipe 的真实性能来源可精准拆解为四大不可替代的通用编译器机制（并清晰标出其边界）：

1. **双向对称 `RS ↔ SS` Scope 迁移 + 代数对偶（贡献 `+63% ~ +67%` vs `TL-Oracle`）**
   - **向寄存器走（`SS → RS`）**：在 `W4A16` 上通过代数对偶 $C^T = B^T A^T$ 将反量化权重改为 `wgmma_rs` 左侧操作数，单步消除 SMEM 往返与 `ldmatrix` 瓶颈，寄存器从 `240 → 95`（配合 `half2` SIMD 与 `d=3` 压至 `80r`），并且把最优 Tile 反向切回高并发 `64×64×64 T128`，最终以 **`180.5 TF`** 击败最优 TileLang `110.4 TF`（**`1.63×`**）与最强 Triton `125.1 TF`（**`1.44×`**）。
   - **向共享内存走（`RS → SS`）**：在官方 `FusedMoE` 上自动将 `GMEM → local.fragment` 迁移至 `shared.dyn`，单步 `+47.3%` 并进而解锁 `d=3/4` RingSMEM（`+37.7%`）与 Hopper `WS1P2C`（`+37.8%`），在不改算子源码的前提下跑到 **`351.4 TF`**（**`1.66×`** vs `TL-Oracle`、**`1.04×`** vs TMA+WS Triton），精确追平人工重写源码的 `TL_ManualSS_Oracle (349.0 TF)`。
2. **`num_stages` 与 Hopper WS 正交解耦（同 Tile 纯编译器净收益 `+11% ~ +28%` vs `TL-Oracle`）**
   - TileLang 只要 `num_stages ≥ 2` 就强制开启 Auto-WS，在短循环 / 高占用算子（`Mamba-2 chunk_state`、`Mamba-2 chunk_scan`、`DeepSeek MLA`）上把寄存器锁死在 `240r` 并浪费一个 WG。LayPipe 独立关闭 WS 同时保留 `d=2/3` 环形缓冲，在**完全相同的 Tile** 上分别提速 **`1.28×`、`1.26×`、`1.11×`**。
3. **$\mathbb{F}_2$ 配对置换打通 Hopper FP8 `wgmma_rs`（净收益 `+13%` vs `TL-Oracle`，`+9%` vs TMA+WS Triton + 修复崩溃）**
   - 原生 TileLang 的 FP8 FA3 `wgmma_rs` 直接崩溃；LayPipe 通过 C++ $\mathbb{F}_2$ 配对置换在寄存器内完成 `P` 矩阵布局对齐，在 `128×256` 同 Tile 上跑出 **`562.1 TF`**（较 `TL-Oracle SS 501.5 TF` 快 **`1.13×`**，较 TMA+WS `Triton 514.1 TF` 快 **`1.09×`**）。
4. **Post-WS 异步 WGMMA 循环旋转（净收益 `+5% ~ +12%` vs `TL-Oracle`，`+18% ~ +48%` vs TMA+WS Triton）**
   - 在 `GQA (453.5 TF)`、`FP16 FA3 D=128 (404.0 TF)`、`FP16 FA3 D=256 (419.9 TF)` 上，TileLang 即使通过 Oracle 搜到退回 `d=1` + 更大 `BN` 依然受限于 Consumer 内部串行等待；LayPipe 通过通用 `FoldZeroFill + wg_wait=-1/1` 循环旋转实现跨迭代 `G2(k) || Softmax(k+1)` 重叠，全面突破 `TL-Oracle` 与 TMA+WS Triton 上限。
5. **诚实的边界与差距诊断**
   - **无冲突单 GEMM / Conv2D 对照组（`Dense FP16 GEMM`、`Hopper FP8 GEMM`、`Conv2D Im2Col`）**：相对 `TL-Best` 仅靠自动寻找最优 `d` 获益 `1.00×–1.13×`，相对 `TL-Oracle` 严格 **`1.00×` 持平**（证明 LayPipe 仅在存在真实物理耦合时发力，无虚高、无负优化）。
   - **相对 Triton 落后 `6%–11%` 的 4 个算子原因透明**：`Dense FP16/FP8 GEMM`（`0.91× / 0.89×`）源于 Triton 使用 `GROUP_M=8` L2 CTA Swizzle 光栅化而 TileLang/OverlapPlaner 源码未加 `T.use_swizzle`；`Mamba-2 chunk_state`（`0.94×`）源于 Triton 寄存器内直接 `tl.trans(x * scale)` 省去了 TileLang 源码里的 `x_shared → x_local → xt_local` 中间拷贝；`Conv2D`（`0.91×`）源于 Triton 直接索引访存避免了 Im2Col 描述符开销。这为下一阶段引入自动 CTA Swizzle 光栅化与冗余片上拷贝消除指明了清晰方向。

---

## 五、环境依赖、TileLang 安装与快速复现

### 5.1 已验证环境与版本矩阵

> **重要提示**：LayPipe 的零侵入 C++ 插件 `liblaypipe_tilelang.so` 需要直接包含 TileLang / TVM 的 C++ 头文件（`src/`、`3rdparty/tvm/include`、`3rdparty/tvm/src`）并链接 `build/lib/{libtilelang.so, libtvm_compiler.so, libtvm_runtime.so}`。**请务必从源码编译安装 TileLang，不要仅用 `pip install tilelang` 预编译 wheel**（wheel 不含 C++ 源码头文件，且可能存在 `libstdc++` ABI 不匹配）。

| 组件 | 要求 | 本项目 H100 实测验证版本 |
|---|---|---|
| **TileLang（上游原版，零修改）** | `v0.1.16`（需 `--recursive` 含 `3rdparty/tvm`） | **`0.1.16+gitb1950fcb`**（commit `b1950fcb081f1b07df68791ababad35f9bdb5962`，`TILELANG_DIRTY=0`） |
| **Python** | `>= 3.10` | `3.10.20` |
| **PyTorch** | `>= 2.4`（匹配本机 CUDA） | `2.13.0+cu126` |
| **CUDA Toolkit (`nvcc`)** | A100 (`sm_80`) `>= 12.1`；H100 (`sm_90a`) `>= 12.4` | `12.8` (`V12.8.61`) |
| **C++ 工具链** | `g++ >= 11` (C++17), `CMake >= 3.26`, `Ninja` | `g++ 11.4.0`, `CMake 4.3.4`, `Ninja` |
| **FFI / 对比基线（可选）** | `apache-tvm-ffi`（随 TileLang 安装）；`triton`（仅横向对比需要） | `tvm_ffi 0.1.11`, `triton 3.7.1` |

### 5.2 第一步：从源码安装上游 TileLang（锁定兼容版本）

```bash
# 0. 建议新建独立 conda 环境并先安装匹配本机 CUDA 的 PyTorch 与构建工具
conda create -n laypipe python=3.10 -y
conda activate laypipe
pip install torch cmake ninja numpy

# 1. 克隆上游 TileLang（必须带 --recursive 拉取 3rdparty/tvm 与 tvm-ffi 子模块）
git clone --recursive https://github.com/tile-ai/tilelang.git
cd tilelang

# 2. 切换到 LayPipe 已完整验证的精确提交（v0.1.16 系列；也可用 git checkout v0.1.16）
git checkout b1950fcb081f1b07df68791ababad35f9bdb5962
git submodule update --init --recursive

# 3. 从源码编译并可编辑安装（会生成 build/lib/libtilelang.so 及 libtvm_*.so）
pip install -e . -v

# （备选：若偏好手动 CMake + Ninja 构建，也可使用如下命令后配合 PYTHONPATH）
# cmake -B build -G Ninja -DUSE_CUDA=ON
# cmake --build build -j"$(nproc)"
# pip install "apache-tvm-ffi>=0.1.11,<0.1.13"

# 4. 确认 C++ 动态库产物就位
ls -lh build/lib/libtilelang.so build/lib/libtvm_compiler.so build/lib/libtvm_runtime.so
export TILELANG_ROOT=$PWD
```

### 5.3 第二步：从零构建 LayPipe C++ 核心库与零侵入插件

> **ABI 一致性提示**：请确保在**同一个 conda 环境**下、使用**同一版本的 `g++`** 编译 TileLang 与 LayPipe。

```bash
cd ..
git clone https://github.com/Xiebaokang/laypipe.git
cd laypipe

# 1. 构建纯 C++17 核心 (liblaypipe_core.so) 与 TileLang 插件 (liblaypipe_tilelang.so)
#    CMake 会按 -DTILELANG_ROOT -> $TILELANG_ROOT -> 当前 Python 环境 tilelang -> ../tilelang 依次自动探测
cmake -B build -G Ninja -DTILELANG_ROOT=$TILELANG_ROOT
cmake --build build -j"$(nproc)"

# 2. 以可编辑模式安装（或直接 export PYTHONPATH=$PWD:$TILELANG_ROOT）
pip install -e . --no-build-isolation
```

### 5.4 第三步：运行测试与评测套件

```bash
export PYTHONPATH=$PWD:/path/to/tilelang

# 1. 全量 M0–M12 回归测试（含 A100 sm_80 专项测试 test_m12_ampere_a100_support.py）
python -m pytest tests/test_m12_ampere_a100_support.py -v
python -m unittest discover -s tests -p "test_m*.py" -v

# 2. 18 个 GPU Kernel 家族 compute-sanitizer --tool memcheck 零错审计
compute-sanitizer --tool memcheck python -m laypipe.bench.audit_worker

# 3. 零偏置「最强 vs 最强」架构自适应评测（H100 跑全部 12 算子，A100 自动跳过 FP8 并切非 WS 搜索空间）
python laypipe/bench/strongest_vs_strongest_bench.py --out results.json
python laypipe/bench/fill_triton_baselines.py

# 4. 重新生成全部 5 张 300-DPI 论文级图表 & 12 页 PPTX 汇报文稿
python docs/generate_figures.py
python docs/generate_ppt.py
```

---

## 六、NVIDIA A100 (`sm_80`) 架构原生支持与验证指南

LayPipe 已实现基于硬件能力标志位（`supports_tma`, `supports_wgmma`, `supports_warp_specialization`, `supports_setmaxnreg`, `supports_fp8_tensorcore`）的**架构感知自适应**，无需任何算子特化补丁即可在 **NVIDIA A100 (`sm_80`)** 上直接运行（自动屏蔽 Hopper 独占的 Warp Specialization / `setmaxnreg` / `TMA` / `WGMMA` / Post-WS 异步调度，转向 `cp.async` + `ldmatrix` + `mma.sync` 多级流水与代数布局优化）：

| 模块 | 已实现的 A100 (`sm_80`) 架构感知机制 | 代码位置 |
|---|---|---|
| **1. 硬件能力建模与物理校验** | `DEFAULT_AMPERE_SPEC`（`163 KiB` SMEM 上限、`81.5 KiB` 2-CTA 悬崖、全套能力标志位）+ `detect_gpu_arch()` 自动检测 + `UnifiedVerifier` 硬拦截 `ws_*`、`post_ws_schedule != "none"` 与 `tma_mbarrier` | [laypipe/schedule/verifier.py](laypipe/schedule/verifier.py) |
| **2. 拷贝探测与 BPP 传播** | `HierarchicalCopyAnalyzer.analyze_g2s(..., supports_tma=False)` 自动将 `TMA` 降级为 `cp.async.16B`/`4B`；`BoundedPermPropagator(supports_tma=False)` 生成 `cp_async_ring` 载体 | [laypipe/algebra/copy_analyzer.py](laypipe/algebra/copy_analyzer.py)<br>[laypipe/bpp/propagator.py](laypipe/bpp/propagator.py) |
| **3. 无 WS 调度构造器** | `ScheduleSpaceConfig.for_arch("sm_80")` 自动将拓扑收敛为 `("single_wg", "overlap")`、清空 `ws_reg_profiles`、使用 `cp_async_minus_one` 槽位核算；`SymmetricScheduleConstructor` 自动过滤 `ws_*` 与 `post_ws_schedules` | [laypipe/schedule/ws_constructor.py](laypipe/schedule/ws_constructor.py) |
| **4. 变异、剪枝、特征与灰盒 BO** | `SymmetricMutationEngine` 剔除 `ws_*` 并让 `coupled_storage_reg` 在 `single_wg`/`overlap` 上执行 `RS↔SS` 鞍点跳变；新增 `AMPERE_SIX_HARDWARE_REGIMES`；`features.py` 动态按 `report` SMEM 上限归一化（不再硬编码 227 KiB）；`co_search_tile_shapes` 透传 `hw` | [laypipe/tuner/mutations.py](laypipe/tuner/mutations.py)<br>[laypipe/tuner/interval_mcm.py](laypipe/tuner/interval_mcm.py)<br>[laypipe/tuner/features.py](laypipe/tuner/features.py)<br>[laypipe/tuner/graybox_bo.py](laypipe/tuner/graybox_bo.py) |
| **5. 双后端与 ptxas 门控** | `TileLangBackendA` 从 `target` 自动解析 `arch`/`hw`，在 `sm_80` 上强制 `ws_producer_reg=0, ws_consumer_reg=0`、跳过 `apply_post_ws_schedule` 并锁定 `tl.disable_warp_specialized=True`；`PtxasFirstGate` 与 `PtxDirectBackendB` 默认 `arch="auto"`（A100 自动输出 `.version 8.0 / .target sm_80` 并以 `nvcc/ptxas -arch=sm_80` 编译） | [laypipe/backends/backend_tilelang.py](laypipe/backends/backend_tilelang.py)<br>[laypipe/backends/backend_ptx.py](laypipe/backends/backend_ptx.py)<br>[laypipe/tuner/ptxas_gate.py](laypipe/tuner/ptxas_gate.py) |
| **6. 评测套件与专项回归测试** | `strongest_vs_strongest_bench.py` 在 A100 上自动跳过 FP8 算子并运行 9 个 FP16/BF16/W4A16 算子的非 WS 搜索；`tests/test_m12_ampere_a100_support.py` 全链路实测 17 算子图校验 + 5 组真实 `sm_80` TileLang/nvcc/ptxas CUBIN 编译 | [laypipe/bench/strongest_vs_strongest_bench.py](laypipe/bench/strongest_vs_strongest_bench.py)<br>[tests/test_m12_ampere_a100_support.py](tests/test_m12_ampere_a100_support.py) |

### 在 A100 机器上拉取与快速验证

```bash
git clone https://github.com/Xiebaokang/laypipe.git && cd laypipe
cmake -B build -G Ninja -DTILELANG_ROOT=$TILELANG_ROOT
cmake --build build -j"$(nproc)"
export PYTHONPATH=$PWD:$TILELANG_ROOT

# 1. 运行 A100 专项端到端测试（校验 / 无 WS 调度 / 变异剪枝 BO / 真实 sm_80 CUBIN 编译）
python -m pytest tests/test_m12_ampere_a100_support.py -v

# 2. 在 A100 上运行架构无关核心测试（代数 / BPP / 灰盒 BO）
python -m pytest tests/test_m0_algebra.py tests/test_m1_bpp_and_repack.py -v

# 3. 在 A100 上运行全 (Tile, Warps) 网格 Order A* vs Order B* vs Joint* 双向牵制摸底实验
#    自动保存日志至 logs/a100_full_grid_probe.log 与 logs/a100_full_grid_probe_results.json
python -m laypipe.bench.a100_full_grid_probe --log-dir logs

# 4. 在 A100 上实测 9 个 FP16/BF16/W4A16 算子的「最强 vs 最强」对比（自动跳过 FP8 与 WS）
python laypipe/bench/strongest_vs_strongest_bench.py --out a100_strongest.json
```
