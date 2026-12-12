# LayPipe：基于三律统一传播与对称 JointIR 的 Layout × Pipeline 联合编译系统

**LayPipe** 是一个面向 NVIDIA Hopper（`sm_90a`）与 Ampere（`sm_80`）的**对称式 Layout × Pipeline 联合编译与灰盒调优系统**。它摒弃传统编译器中“先 Layout 后 Pipeline（Triton）”或“先 Pipeline 后 Layout（TileLang）”的单向顺序割裂，采用 **双前端真实 Tile 扩展线性布局（ELL）+ 三律统一三方向传播器 + 5D 硬件帕累托坍缩 + 对称三元联合搜索 + 零侵入 C++ 插件（`TILELANG_DIRTY = 0`）**，在不修改上游 TileLang 源码的前提下，协同优化张量内存布局、片上存储层次与异步软件流水线。

---

## 一、最新系统实测性能对比（LayPipe vs TileLang vs Triton）

我们在 **NVIDIA H100 PCIe 80GB** 上选取了 **9 个覆盖核心编译特性的真实 Kernel**（包含转置融合 GEMM、IEEE-754 FP4/INT4/INT8 量化反量化、FusedMoE 双 GEMM、FP8 FlashAttention-3、GQA、DeepSeek FP8-KV MLA 与 Mamba-2 SSD），与 **TileLang 0.1.16** 及 **Triton 3.7.1** 进行零偏置「最强 vs 最强」同场实测（3 独立随机种子交错 **Cold-L2 CUDA Graph** 重放 + 1000 次 Bootstrap 95% 置信区间 + PyTorch FP32 数值精度审计）：

> **评测对齐说明（重要）**：
> - **TileLang 基线（用户指定 Buffer 层次）**：TileLang 源码中的片上 Buffer 存储层次（如 `T.alloc_shared` / `T.alloc_fragment`）均由**用户在 Kernel 源码中显式指定**。我们在完整的 `(BM, BN, BK, threads)` 网格中同时汇报 **`TileLang-Default`**（默认 `num_stages` + 自动 WS）与 **`TileLang-Best`**（进一步扫描最优 `num_stages ∈ {1,2,3,4}`，代表最严苛的 TileLang 上限）。
> - **Triton 3.7.1 基线**：在完整 `(BM, BN, BK, num_warps, num_stages, warp_specialize)` 网格内全量调优（Hopper 算子启用 `tl.make_tensor_descriptor` TMA 与 `warp_specialize`），取最强合法配置 **`Triton-Best`**。
> - **LayPipe（最新系统）**：输入与 TileLang **完全相同的规范 Kernel 源码及前端 `(BM, BN, BK, threads)` 网格**，由编译器自动完成布局冲突传播/吸收、Buffer Scope 迁移（`SS ↔ RS`）、异步流水深度与 Warp Specialization 联合决策。

![LayPipe 最新系统 H100 9 算子实测性能对比](docs/figures/fig_latest_9ops_benchmark.png)

### 1.1 NVIDIA H100 (`sm_90a`) 9 个代表性 Kernel 完整实测数据表（原始数据：[docs/latest_9ops_h100.json](docs/latest_9ops_h100.json)）

| Kernel | 规模 / 精度 | `TileLang-Default`<br>*(用户指定 Buffer)* | `TileLang-Best`<br>*(+调优 `d`, 用户指定 Buffer)* | `Triton-Best`<br>*(3.7.1 最强调优)* | **`LayPipe`**<br>*(最新系统)* | vs `TL-Best`<br>*(95% CI)* | vs `Triton-Best`<br>*(95% CI)* | 触发的核心 LayPipe 机制 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **BF16 Gated GEMM** `(X*G^T)@W` | `2048³ BF16` | `31.7 TF` | `31.7 TF` | `99.2 TF` | **`111.1 TF`** | **`3.50×`** `[3.50–3.51]` | **`1.12×`** `[1.12–1.12]` | Law-1a Swizzle/`LDSM.T` + `SS→RS` (`A_gated`) + 关误开 WS |
| **Marlin FP4 (E2M1)** | `2048×4096×4096` | `147.4 TF` | `149.8 TF` | `169.7 TF` | **`203.8 TF`** | **`1.36×`** `[1.36–1.36]` | **`1.20×`** `[1.20–1.20]` | Law-3 双线性对偶 `stop1d` → `WGMMA-RS`（0B 反量化 SMEM） |
| **W4A16 INT4 Linear** | `2048³ INT4` | `111.7 TF` | `111.7 TF` | `133.1 TF` | **`186.9 TF`** | **`1.68×`** `[1.67–1.68]` | **`1.40×`** `[1.40–1.40]` | Law-3 `DualRS` + `half2` SIMD + 小 Tile 高并发联合迁移 |
| **W8A16 Group-32** | `2048³ INT8 G32` | `134.9 TF` | `135.3 TF` | `143.6 TF` | **`143.9 TF`** | **`1.06×`** `[1.06–1.06]` | `0.98×`* `[0.98–0.98]` | Law-1b 零 SMEM Scale (`stop1b_g2r`) + `RS` 对偶避 SMEM 墙 |
| **FusedMoE Gate+Up** | `2048³ 2-GEMM` | `198.7 TF` | `200.7 TF` | `334.4 TF` | **`362.2 TF`** | **`1.79×`** `[1.77–1.80]` | **`1.08×`** `[1.08–1.08]` | 对称 `RS→SS` Scope 迁出碎片 → 解锁 TMA + `d=4` + `WS1P2C` |
| **FP8 FA3 D=128** *(原生 RS 崩溃)* | `B4 H32 S2048` | `437.9 TF` | `467.6 TF` | `482.2 TF` | **`526.6 TF`** | **`1.13×`** `[1.12–1.13]` | **`1.09×`** `[1.09–1.10]` | $\mathbb{F}_2$ 配对置换救活 Hopper FP8 `wgmma_rs` + `WS1P2C` |
| **GQA Forward** | `B1 H32 G8 S4096` | `348.3 TF` | `373.2 TF` | `285.1 TF` | **`418.0 TF`** | **`1.12×`** `[1.11–1.13]` | **`1.46×`** `[1.46–1.47]` | 链式 `RS` + Post-WS 异步 WGMMA 循环旋转 (`G2 \|\| Softmax`) |
| **DeepSeek FP8-KV MLA** | `B64 H128 D512+64` | `110.7 TF` | `110.3 TF` | `117.1 TF` | **`123.1 TF`** | **`1.12×`** `[1.11–1.12]` | **`1.05×`** `[1.05–1.05]` | 扇出感知 + 正交关闭强制 Auto-WS 保留 `d=2` 环形缓冲 |
| **Mamba-2 `chunk_scan`** | `B4 H80 S4096` | `83.3 TF` | `83.4 TF` | `76.0 TF` | **`105.0 TF`** | **`1.26×`** `[1.26–1.26]` | **`1.38×`** `[1.38–1.38]` | 短循环正交关闭 Auto-WS 释放 SMEM/并发 |
| **几何平均（9 算子汇总）** | — | — | — | — | — | **`1.44×`** *(vs Def **`1.47×`**)* | **`1.18×`** | **vs TileLang 9/9 全胜；vs Triton 8 胜 1 平** |

> *注：`W8A16 Group-32` 在 4 路同场测试中 `LayPipe (119.39 µs, 143.9 TF)` 与 `Triton-Best (119.68 µs, 143.6 TF)` 基本持平（`1.00×`），在随后的独立 2 路复测中为 `0.98×`，属于统计持平区间；全部 9 个算子数值最大绝对误差 `MaxErr ∈ [0.0000, 0.0625]`。*

### 1.2 NVIDIA A100 (`sm_80`) 7 个原生支持算子实测对比（原始数据：[docs/latest_7ops_a100.json](docs/latest_7ops_a100.json)）

我们在 **NVIDIA A100-SXM4-80GB (`sm_80`)** 上采用完全一致的零偏置评测协议（同场 Cold-L2 3-Seed CUDA Graph + 1000 次 Bootstrap 95% CI + PyTorch FP32 数值精度审计，TileLang 与 LayPipe 共享完全相同的 `(BM, BN, BK, threads)` 合法搜索网格，Triton 3.7.1 切换为 A100 最优调优的非 TMA 指针 / `cp.async` 基线），对上述 9 个算子中 **A100 硬件原生支持的 7 个算子**进行了全量实测；由于 A100 (`sm_80`) 不具备 FP8 Tensor Core，`FP8 FA3 D=128` 与 `DeepSeek FP8-KV MLA` 两个 FP8 算子由系统根据 `hw.supports_fp8_tensorcore=False` 自动跳过。

![LayPipe 最新系统 A100 7 算子实测性能对比](docs/figures/fig_latest_7ops_a100_benchmark.png)

| Kernel | 规模 / 精度 | `TileLang-Default`<br>*(用户指定 Buffer)* | `TileLang-Best`<br>*(+调优 `d`, 用户指定 Buffer)* | `Triton-Best`<br>*(3.7.1 A100 最强调优)* | **`LayPipe`**<br>*(Ampere 原生)* | vs `TL-Best`<br>*(95% CI)* | vs `Triton-Best`<br>*(95% CI)* | 触发的核心 LayPipe (A100) 机制 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **BF16 Gated GEMM** `(X*G^T)@W` | `2048³ BF16` | `24.9 TF` | `30.0 TF` | `78.4 TF` | **`55.1 TF`** | **`1.83×`** `[1.83–1.84]` | `0.70×` `[0.70–0.70]` | Law-1a Swizzle/`LDSM.T` + `SS→RS` (`A_gated` 0B SMEM) |
| **Marlin FP4 (E2M1)** | `2048×4096×4096` | `118.2 TF` | `130.8 TF` | `82.1 TF` | **`141.7 TF`** | **`1.09×`** `[1.08–1.09]` | **`1.74×`** `[1.73–1.74]` | Ampere `Native-SR`（`mma.sync` 原生寄存器右操作数，0B 反量化 SMEM） |
| **W4A16 INT4 Linear** | `2048³ INT4` | `71.5 TF` | `96.8 TF` | `59.4 TF` | **`108.8 TF`** | **`1.12×`** `[1.12–1.13]` | **`1.84×`** `[1.84–1.84]` | `half2` SIMD 快速反量化（FastCast）+ `d=1` 高并发 |
| **W8A16 Group-32** | `2048³ INT8 G32` | `93.4 TF` | `114.2 TF` | `85.9 TF` | **`122.1 TF`** | **`1.06×`** `[1.06–1.07]` | **`1.41×`** `[1.40–1.41]` | Law-1b 零 SMEM Scale (`stop1b_g2r`) + `d=1` 高并发 |
| **FusedMoE Gate+Up** | `2048³ 2-GEMM` | `104.7 TF` | `114.1 TF` | `172.2 TF` | **`178.8 TF`** | **`1.57×`** `[1.56–1.57]` | **`1.04×`** `[1.04–1.04]` | 对称 `RS→SS` 迁出 `input_buf` 降寄存器 (`254→222r`) + `cp.async` |
| **FP8 FA3 D=128** | `B4 H32 S2048` | *N/A* | *N/A* | *N/A* | *Skipped* | — | — | A100 (`sm_80`) 硬件不支持 FP8 Tensor Core（自动跳过） |
| **GQA Forward** | `B1 H32 G8 S4096` | `171.6 TF` | `184.4 TF` | `174.1 TF` | **`184.4 TF`** | **`1.00×`** `[1.00–1.00]` | **`1.06×`** `[1.06–1.07]` | 链式 `RS` + 自动收敛至 `d=1`（降 REG `255→186r`、SMEM `80→48 KiB`） |
| **DeepSeek FP8-KV MLA** | `B64 H128 D512+64` | *N/A* | *N/A* | *N/A* | *Skipped* | — | — | A100 (`sm_80`) 硬件不支持 FP8 Tensor Core（自动跳过） |
| **Mamba-2 `chunk_scan`** | `B4 H80 S4096` | `51.8 TF` | `52.5 TF` | `71.5 TF` | **`52.4 TF`** | **`1.00×`** `[1.00–1.00]` | `0.73×` `[0.73–0.73]` | 短循环 `d=1` 自动收敛（无 Hopper 误开 WS 代价，与 `TL-Best` 持平） |
| **几何平均（7 算子汇总）** | — | — | — | — | — | **`1.21×`** *(vs Def **`1.38×`**)* | **`1.14×`** | **vs TileLang 7/7 零回退（5 胜 2 平）；vs Triton 5 胜 2 负** |

![LayPipe A100 硬件资源画像与性能来源实证](docs/figures/fig_latest_7ops_a100_perf_sources.png)

> **A100 (`sm_80`) 与 H100 (`sm_90a`) 跨架构机制对比总结**：
> - **Ampere 原生寄存器右操作数（`Native-SR`）与量化反量化收益显著**：由于 Ampere `mma.sync` 原生支持 `Reg × Reg → Reg`，LayPipe 在 **`Marlin FP4`** 上无需触发 Hopper 双线性对偶转置，直接以 `Native-SR` 将动态 SMEM 从 **`26 → 10 KiB`（`-61%`）** 并切入 `64×64×64 T64` 高并发点，取得 **`141.7 TF`（`1.09×` vs `TL-Best`、`1.74×` vs `Triton-Best`）**；在 **`W4A16 INT4`**（`108.8 TF`，**`1.12×` vs `TL-Best`、`1.84×` vs `Triton-Best`**）与 **`W8A16 Group-32`**（`122.1 TF`，**`1.06×` vs `TL-Best`、`1.41×` vs `Triton-Best`**）上同样依靠 `half2` SIMD 与零 SMEM Scale 稳定胜出。
> - **对称双向 Scope 迁移（`SS→RS` / `RS→SS`）跨代通用**：在 **`FusedMoE Gate+Up`** 上，LayPipe 反向将 `input_buf` 从寄存器迁入 SMEM，将寄存器从 **`254r → 222r`** 并解锁 2 级流水，达 **`178.8 TF`（`1.57×` vs `TL-Best`、`1.04×` vs `Triton-Best`）**；在 **`BF16 Gated GEMM`** 上通过 `A_gated` `SS→RS` + Swizzle 较 `TL-Best` 提速 **`1.83×`（`30.0 → 55.1 TF`）**（但受限于上游 TileLang 在 `sm_80` 未能对转置读 `G_shared[j, i]` 发射 `cp.async`，仍低于发射 3 级 `cp.async` 的 Triton `78.4 TF`）。
> - **无 Hopper WS / WGMMA 算子实现严格零回退**：**`GQA Forward`** 与 **`Mamba-2 chunk_scan`** 在 H100 上的额外加速分别依赖 Hopper Post-WS Async WGMMA 循环旋转与关闭强制 Auto-WS；在无 WS 的 A100 上，LayPipe 自动收敛至最优 `d=1`（`GQA` **`184.4 TF`，`1.00×` vs `TL-Best`、`1.07×` vs `TL-Default`、`1.06×` vs `Triton-Best`**；`Mamba-2` **`52.4 TF`，`1.00×` vs `TL-Best`**，Triton 因 `127r` 4-CTA 并发达到 `71.5 TF`），全部 7 个算子数值最大绝对误差 `MaxErr ∈ [0.0000, 0.0625]`。

---

## 二、性能来源剖析（附实测硬件遥测数据）

下面的硬件遥测图直接对比了上述 9 个算子在 H100 上编译产物（`ptxas` / Triton metadata）的 **每线程寄存器数（REG/thread）** 与 **动态共享内存占用（SMEM KiB/CTA）**，直观解释了 LayPipe 性能增益的底层物理来源：

![LayPipe 硬件资源画像与性能来源实证](docs/figures/fig_latest_perf_sources.png)

总体而言，LayPipe 的净性能增益来自 **两大类相互协同的编译机制**：

### 1. 更低开销的 Layout 冲突吸收（用代数定律替代高代价 SMEM 往返与冗余搬运）
- **跨层解耦 Swizzle / `LDSM.T` + `SS→RS` 消除中间张量 SMEM 往返**
  - 在 **`BF16 Gated GEMM`** 中，TileLang 用户指定的 `A_gated` 位于 `shared.dyn` 且叠加转置读 `G[j, i]` 与自动 WS，导致寄存器飙至 **`240r`**、SMEM 占 **`138 KiB`**，性能受限于 **`31.7 TF`**；LayPipe 通过 Law 1a 注入无 Bank 冲突 Swizzle 并将 `A_gated` 自动迁入寄存器直连 `wgmma_rs`，将寄存器压到 **`128r`（跨过 2-CTA 悬崖）**、SMEM 骤降 **`76%`（`138 → 33 KiB`）**，吞吐跃升至 **`111.1 TF`（`3.50×` vs TileLang-Best，`1.12×` vs Triton-Best）**。
- **双线性代数对偶 `(AB)^T = B^T A^T`（Law 3 `stop1d_carrier_duality`）消除反量化权重 SMEM**
  - 在 Hopper `wgmma` 上，右操作数 $B$ 必须来自 SMEM；因此原生 TileLang 的量化反量化权重只能写回 SMEM 走 `wgmma_ss`。LayPipe 自动应用代数对偶 $(AB)^T = B^T A^T$ 将反量化权重映射到 `wgmma_rs` 左侧寄存器操作数：
    - **`Marlin FP4 (E2M1)`**：SMEM 骤降 **`67%`（`79 → 26 KiB`，对比 Triton `128 KiB` 省 `80%`）**，吞吐从 `149.8 TF` 升至 **`203.8 TF`（`1.36×` vs TileLang，`1.20×` vs Triton）**；
    - **`W4A16 INT4 Linear`**：叠加 `TVectorizable` `half2` SIMD 反量化，寄存器从 **`168r → 84r`（减半）**、SMEM 从 `74 → 41 KiB`，并自动切换至更高并发的 `64×64×64 d=4` 区域，达到 **`186.9 TF`（`1.68×` vs TileLang，`1.40×` vs Triton）**。
- **零 SMEM 直接读取（Law 1b）与 $\mathbb{F}_2$ 配对置换打通原生崩溃的 `wgmma_rs`**
  - **`W8A16 Group-32`**：Scale 走零 SMEM `stop1b_g2r` 配合 `RS` 对偶，SMEM 从 **`92 → 73 KiB`（`-21%`）**，避免高流水深度撞击 `227 KiB` 容量墙，较 TileLang-Best 提速 **`1.06×`** 并追平 Triton-Best。
  - **`FP8 FA3 D=128`**：原生 TileLang 的 FP8 `wgmma_rs` 直接崩溃，只能退守 `SS`（`467.6 TF`）；LayPipe 通过 C++ $\mathbb{F}_2$ 配对置换在寄存器内对齐 `P` 布局，免去 `P` 矩阵 SMEM 往返，在同等 `168r` 下跑出 **`526.6 TF`（`1.13×` vs TileLang，`1.09×` vs Triton）**。
  - *(此外，针对寄存器同层细粒度冲突且无 SMEM 预算的场景，LayPipe 的 Law 2 滤子分解 `stop1c_filtration_shfl` 会自动下沉为最小轮次 `__shfl_xor_sync`，同时把纯线程内寄存器重命名、Load 级 Warp 对齐、Reduce 归约轴吸收与兄弟正面对消全部统一在 5D Pareto 零开销坍缩中。)*

### 2. Layout × Pipeline 联合决策（打破单向顺序次优陷阱）
- **对称双向 `RS → SS` Scope 升格解锁 Hopper TMA + `d=4` + `WS1P2C`**
  - LayPipe 并非盲目把一切放寄存器：在官方 **`FusedMoE Gate+Up`** 中，用户源码把 `input_buf` 放在 `local.fragment`，直接阻断了 Hopper TMA 与 Warp Specialization（TileLang-Best 停在 `200.7 TF`）。LayPipe 反向将其迁入 `shared.dyn`（SMEM 从 `65 → 194 KiB` 精准投入）以解锁 `d=4` RingSMEM 与 `WS1P2C`（REG `186 → 168`），吞吐飙升至 **`362.2 TF`（`1.79×` vs TileLang-Best，`1.08×` vs TMA+WS Triton）**。
- **正交解耦流水深度 `d` 与 Hopper Auto-WS**
  - TileLang 只要 `num_stages ≥ 2` 就强开 Auto-WS，在短循环算子上浪费 Producer WarpGroup 并挤压 SMEM/寄存器并发。LayPipe 将 `d` 与 WS 开关正交解耦，在 **`Mamba-2 chunk_scan`** 上关闭 WS 保留 `d=2`，SMEM 减半（`68 → 34 KiB`，Triton 为 `112 KiB / 227r`），提速至 **`105.0 TF`（`1.26×` vs TileLang，`1.38×` vs Triton）**；在 **`DeepSeek FP8-KV MLA`** 上同样以 `d=2 single_wg` 达到 **`123.1 TF`（`1.12×` vs TileLang，`1.05×` vs Triton）**。
- **Post-WS Consumer 内部异步 WGMMA 循环旋转**
  - 在 **`GQA Forward`** 上，LayPipe 与 TileLang 占用完全相同的硬件资源（**`168r`、`162 KiB SMEM`**），通过通用 `ApplyPostWSAsyncWgmmaSchedulePass`（`wg_wait=-1/1` 循环旋转）把 `G2(k)` 与 `Softmax(k+1)` 重叠执行，吞吐从 `373.2 TF` 提升至 **`418.0 TF`（`1.12×` vs TileLang-Best，`1.46×` vs Triton-Best）**。

---

## 三、LayPipe 系统架构总览（System Overview）

LayPipe 采用**无环 5-Stage 对称联合编译架构**，核心驱动引擎为**三律统一三方向传播器（3-Law Unified Propagator）**与**对称三元 `(Tile/Warps × Layout × Pipeline)` 联合搜索**：

![LayPipe 最新 5-Stage + 3-Law 系统架构总览](docs/figures/fig_latest_system_overview.png)

### 3.1 五阶段核心模块与代码索引

| 阶段 | 核心模块 | 核心职责与设计亮点 |
|---|---|---|
| **Stage 0**<br>硬件画像与双前端 ELL 提升 | [laypipe/schedule/verifier.py](laypipe/schedule/verifier.py)<br>[laypipe/algebra/ell.py](laypipe/algebra/ell.py)<br>[laypipe/ir/tir_extractor.py](laypipe/ir/tir_extractor.py)<br>[laypipe/ir/triton_extractor.py](laypipe/ir/triton_extractor.py) | • **精确 ISA 画像**：区分 Hopper `wgmma`（`A∈{reg,smem}, B∈{smem}`）与 Ampere A100 `mma.sync`（`100% Reg×Reg→Reg`）；<br>• **双前端统一提升**：将 TileLang TIR 与 Triton TTIR 统一提升为带真实 Tile 尺寸、`warp` 维度、亚字节位 $b_{-1}$ 及对齐 `HybridAddressMap` 的 `ExtendedLinearLayout (ELL)` 与 `TileFlowGraph`；<br>• 自动识别对称可迁移边（`RS ↔ SS`）与多消费者 `Fan-Out`。 |
| **Stage 1**<br>纯 Anchor-First 布局推断 | [laypipe/bpp/initializer.py](laypipe/bpp/initializer.py)<br>[laypipe/compiler.py](laypipe/compiler.py) | • 从宽粒度硬件锚点出发沿无损算子双向推导；<br>• **彻底废除旧版“真假冲突/Orbit”前置切分**，将所有 $M_{\text{src}} \neq M_{\text{dst}}$ 边统一暴露为 `ConflictEdge` 交由 Stage 2 三律引擎裁决。 |
| **Stage 2**<br>三律统一三方向传播 & 5D Pareto 坍缩 | [laypipe/bpp/op_algebra.py](laypipe/bpp/op_algebra.py)<br>[laypipe/bpp/propagator.py](laypipe/bpp/propagator.py)<br>[laypipe/algebra/filtration.py](laypipe/algebra/filtration.py) | • **完整三方向 BFS**：上游（Dir 1）、下游 + Store Coalescing 闭合守卫（Dir 2）、跨分支兄弟回折（Dir 3：二元 `Elem` 与跨形状 `MMA` 收缩轴 $P_K$，完整保留兄弟分支落点身份与局部上下文）；<br>• **三律统一求解**：<br>  ① **Law 1 跨层解耦**（$T = R \cdot W$）：SMEM Swizzle/`LDSM.T`（`stop1a`）、直接 G2R / 0 开销 Load Warp 对齐（`stop1b`）、静态权重 HBM 重排（`stop2`）；<br>  ② **Law 2 同层滤子分解**（$T = T_{\text{intra\_warp}} \cdot T_{\text{coarse}}$）：保 128b LDG + 最小轮次 Warp-SHFL（`stop1c`）及退化 0 轮寄存器重命名；<br>  ③ **Law 3 算子语义不变群**（$G_{\text{op}}$）：`Reduce` 核吸收、兄弟正面对消（$T \cdot T^{-1} = I$）、Hopper 双线性对偶 $(AB)^T = B^T A^T$（`stop1d` → FP4/INT4 `WGMMA-RS`）；<br>• **5D 硬件代价前沿** `(comm, mem_d1, mem_d3, smem_tier, shfl_rounds)`：任意零开销解 `(0,0,0,0,0)` 自动坍缩为唯一解（Stage 3 严格 `×1` 零膨胀）。 |
| **Stage 3**<br>对称联合构造与灰盒调优 | [laypipe/schedule/ws_constructor.py](laypipe/schedule/ws_constructor.py)<br>[laypipe/tuner/interval_mcm.py](laypipe/tuner/interval_mcm.py)<br>[laypipe/tuner/ptxas_gate.py](laypipe/tuner/ptxas_gate.py)<br>[laypipe/tuner/graybox_bo.py](laypipe/tuner/graybox_bo.py) | • 对称枚举 `Tile/Warps × 5D Pareto 停止点（含兄弟落点重定向 e0→e1）× RS↔SS × 深度 d × WS 拓扑 × AsyncWG`；<br>• `UnifiedVerifier` 强制拦截 SMEM 容量墙（`227 KiB` H100 / `163 KiB` A100）、`128r` 2-CTA 悬崖、`setmaxnreg` 守恒与死锁；<br>• C++17 6-Regime 区间 Max-Plus（MCM）+ Wave 量化 + 架构感知 MIO/SHFL 队列模型 + `ptxas`-First 门控 + Matern-5/2 ARD 灰盒 BO。 |
| **Stage 4**<br>确定性零侵入多后端 Lowering | [csrc/tilelang_passes/deterministic_lower.cc](csrc/tilelang_passes/deterministic_lower.cc)<br>[laypipe/backends/backend_tilelang.py](laypipe/backends/backend_tilelang.py)<br>[laypipe/backends/backend_triton.py](laypipe/backends/backend_triton.py)<br>[laypipe/backends/backend_ptx.py](laypipe/backends/backend_ptx.py) | • **Backend A（TileLang C++ 插件 `liblaypipe_tilelang.so`，`TILELANG_DIRTY=0`）**：对称 `RS↔SS` 迁移、精准 Swizzle 注入、代数 GEMM 对偶 + `half2` SIMD 反量化、`ApplyFiltrationShflPass`（实发 `__shfl_xor_sync`）、$\mathbb{F}_2$ 配对置换、Post-WS 异步 WGMMA 循环旋转、`if/else` 异构 SMEM 自动克隆与 Dual Codegen；<br>• **Backend C（`TritonBackendC`）**：按最优 `(u*, L*, P*)` 确定性编译并抽取真实 `regs / spills / smem / async_cp / shfl` 遥测；<br>• **Backend B（`PtxDirectBackendB`）**：独立 PTX 直出（支持 `sm_80` / `sm_90a`）。 |

> **NVIDIA A100 (`sm_80`) 原生支持**：LayPipe 全部模块均基于硬件能力标志位（`supports_tma`、`supports_wgmma`、`supports_warp_specialization`、`supports_setmaxnreg`、`supports_fp8_tensorcore`）自适应切换，在 A100 上自动启用纯 `Reg×Reg→Reg` 的 `mma.sync` 建模、`hw.supports_wgmma` 门控 MIO 代价模型与无 WS 的 `cp.async` 多级流水搜索空间。

---

## 四、环境依赖与安装指南（Triton + TileLang + LayPipe）

### 4.1 已验证版本矩阵

> **重要提示**：LayPipe 的零侵入 C++ 插件 `liblaypipe_tilelang.so` 需直接引用 TileLang / TVM 的 C++ 头文件并链接 `libtilelang.so / libtvm_compiler.so / libtvm_runtime.so`。**请务必从源码编译安装 TileLang，不要仅通过预编译 wheel 安装**（wheel 不含 C++ 头文件且易产生 `libstdc++` ABI 冲突）。

| 组件 | 版本要求 | 本项目 H100 实测验证版本 |
|---|---|---|
| **Python** | `>= 3.10` | `3.10.20` |
| **PyTorch** | `>= 2.4`（匹配本机 CUDA） | `2.13.0+cu126` |
| **Triton** | `>= 3.2`（Hopper TMA+WS 推荐 `3.7+`） | **`3.7.1`** |
| **TileLang（上游原版，零改动）** | `v0.1.16`（需 `--recursive` 含 `3rdparty/tvm`） | **`0.1.16+gitb1950fcb`** (`b1950fcb081f1b07df68791ababad35f9bdb5962`, `TILELANG_DIRTY=0`) |
| **CUDA Toolkit (`nvcc`)** | A100 (`sm_80`) `>= 12.1`；H100 (`sm_90a`) `>= 12.4` | `12.6 / 12.8` |
| **C++ 构建工具链** | `g++ >= 11` (C++17), `CMake >= 3.26`, `Ninja` | `g++ 11.4.0`, `CMake 4.3.4`, `Ninja` |
| **FFI / 绘图（可选）** | `apache-tvm-ffi`（随 TileLang 安装）；`matplotlib`（仅重新绘图需要） | `tvm_ffi 0.1.11`, `matplotlib 3.10.9` |

### 4.2 第一步：创建 Conda 环境并安装 PyTorch 与 Triton

```bash
# 1. 创建独立 Python 3.10 环境
conda create -n laypipe python=3.10 -y
conda activate laypipe

# 2. 安装匹配本机 CUDA 的 PyTorch 与构建工具（以 CUDA 12.6 为例，可按本机驱动调整索引）
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install cmake ninja numpy pytest

# 3. 安装 / 确认 Triton 3.7.1（PyTorch Linux 通常会自动携带配套 Triton；也可显式锁定）
pip install "triton==3.7.1"
python -c "import torch, triton; print('torch:', torch.__version__, 'triton:', triton.__version__)"
```

### 4.3 第二步：从源码编译安装上游 TileLang（锁定兼容提交）

```bash
# 1. 克隆上游 TileLang（必须带 --recursive 拉取 3rdparty/tvm 与 tvm-ffi 子模块）
git clone --recursive https://github.com/tile-ai/tilelang.git
cd tilelang

# 2. 切换到 LayPipe 已完整验证的精确提交（上游零修改）
git checkout b1950fcb081f1b07df68791ababad35f9bdb5962
git submodule update --init --recursive

# 3. 从源码编译并可编辑安装（会生成 build/lib/libtilelang.so 及 libtvm_*.so）
pip install -e . -v

# （备选：若偏好手动 CMake + Ninja 构建）
# cmake -B build -G Ninja -DUSE_CUDA=ON
# cmake --build build -j"$(nproc)"
# pip install "apache-tvm-ffi>=0.1.11,<0.1.13"

# 4. 验证动态库产物就位并记录路径
ls -lh build/lib/libtilelang.so build/lib/libtvm_compiler.so build/lib/libtvm_runtime.so
export TILELANG_ROOT=$PWD
cd ..
```

### 4.4 第三步：编译并安装 LayPipe

> **ABI 一致性提示**：请确保在**同一个 conda 环境**下、使用**同一版本的 `g++`** 编译 TileLang 与 LayPipe。

```bash
# 1. 克隆 LayPipe 仓库
git clone https://github.com/Xiebaokang/laypipe.git
cd laypipe

# 2. 构建纯 C++17 代数/剪枝核心 (liblaypipe_core.so) 与零侵入 TileLang 插件 (liblaypipe_tilelang.so)
#    CMake 会按 -DTILELANG_ROOT -> $TILELANG_ROOT -> 当前 Python 环境 tilelang -> ../tilelang 依次自动探测
cmake -B build -G Ninja -DTILELANG_ROOT=$TILELANG_ROOT
cmake --build build -j"$(nproc)"

# 3. 以可编辑模式安装 LayPipe Python 包
pip install -e . --no-build-isolation
```

### 4.5 第四步：快速验证与复现

```bash
export PYTHONPATH=$PWD:$TILELANG_ROOT

# 1. 运行全量回归测试（M0–M15，共 80 项：覆盖代数、3-Law 三方向传播、Marlin FP4、A100 sm_80、C++ SHFL/Duality/AsyncWG Pass）
python -m pytest tests/ -v

# 2. 复现本文档代表性 Kernel 实测对比（自动识别 H100 9 算子 / A100 7 算子并跳过不支持的 FP8 算子）
python laypipe/bench/laypipe_latest_showcase_bench.py --out docs/latest_9ops_h100.json   # H100 (sm_90a)
python laypipe/bench/laypipe_latest_showcase_bench.py --out docs/latest_7ops_a100.json   # A100 (sm_80)

# 3. 重新生成 300-DPI 性能对比图、硬件遥测归因图与系统总览图（需 matplotlib）
python docs/generate_latest_figures.py                # 按可用 JSON 生成 H100 + A100 图
python docs/generate_latest_figures.py --a100-only    # 仅重新生成 A100 实测图

# 4. （A100 sm_80 专项验证与全网格双向牵制摸底）
python -m pytest tests/test_m12_ampere_a100_support.py tests/test_m15_unified_strategies_fp4_a100.py -v
python -m laypipe.bench.a100_full_grid_probe --log-dir logs
```
