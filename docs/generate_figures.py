"""Generate publication-grade 300-DPI Chinese/English figures for LayPipe README & PPTX.

Run with `python docs/generate_figures.py`.
Produces:
  - docs/figures/fig1_predev_coupling_evidence.png  (Pre-development Exp 1-4 H100 discoveries)
  - docs/figures/fig2_laypipe_architecture.png      (5-Layer Symmetric Architecture Diagram)
  - docs/figures/fig3_strongest_tflops.png          (12-Op Strongest-vs-Strongest TFLOPS Bar Chart)
  - docs/figures/fig4_speedup_summary.png           (12-Op Speedup vs TL-Best, TL-Oracle, Triton-Best)
  - docs/figures/fig5_causal_ablation.png           (6-Family Step-by-Step Causal Ablation Breakdown)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Configure crisp Chinese + English font with graceful fallback across Linux/macOS/Windows
_FONT_CANDIDATES = [
    os.environ.get("LAYPIPE_FONT_PATH", ""),
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]
for _fp in _FONT_CANDIDATES:
    if _fp and Path(_fp).is_file():
        font_manager.fontManager.addfont(_fp)
        _prop = font_manager.FontProperties(fname=_fp)
        plt.rcParams["font.family"] = _prop.get_name()
        break
else:
    plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "Noto Sans CJK SC", "Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Harmonious academic palette (colorblind-safe, high contrast on white)
C_NAVY = "#1B365D"
C_BLUE = "#2E6FBF"
C_TEAL = "#1F9D8B"
C_ORANGE = "#E87A24"
C_RED = "#C93B3B"
C_PURPLE = "#6F4E9F"
C_GRAY = "#6C7A89"
C_LIGHT_BG = "#F6F8FB"
C_BORDER = "#D0D7E2"


def generate_fig1_predev_evidence() -> Path:
    """Figure 1: 4-panel pre-development H100 physical coupling discoveries (Exp 1-4)."""
    fig = plt.figure(figsize=(16.0, 9.6), dpi=300, facecolor="white")
    fig.suptitle(
        "系统开发前 H100 前置实证：Layout × Pipeline 双向物理耦合与单向优化陷阱 (Exp 1–4)",
        fontsize=17,
        fontweight="bold",
        color=C_NAVY,
        y=0.975,
    )
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.22, left=0.06, right=0.97, top=0.90, bottom=0.07)

    # ------------------------------------------------------------------
    # Panel A: Exp 4 4x4 Saddle Heatmap (Exact H100 measured µs, n_spills=0)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    mat = np.array([
        [462.00, 328.40, 295.12, 312.50],  # Native (Stop 0)
        [315.90, 186.50, 154.73, 168.32],  # Prop_G_SMEM (Stop 1a, LDSM.T)
        [407.06, 192.40, 156.60, 171.20],  # Prop_G_HBM (Stop 2)
        [295.12, 216.02, 339.55, 358.20],  # Prop_X_HBM (Stop 2, 194r @ s=3)
    ])
    regs_cta = [
        ["124r·2CTA", "126r·2CTA", "128r·2CTA", "130r·1CTA"],
        ["122r·2CTA", "124r·2CTA", "126r·2CTA", "128r·1CTA"],
        ["122r·2CTA", "124r·2CTA", "126r·2CTA", "128r·1CTA"],
        ["124r·2CTA", "128r·2CTA", "194r·1CTA!", "196r·1CTA!"],
    ]
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=145, vmax=440)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["s=1\n(串行)", "s=2\n(64 KiB)", "s=3\n(112 KiB)", "s=4\n(160 KiB\n→1CTA)"], fontsize=9.5)
    ax.set_yticks(range(4))
    ax.set_yticklabels(["Native\n(Stop 0)", "Prop_G_SMEM\n(Stop 1a)", "Prop_G_HBM\n(Stop 2)", "Prop_X_HBM\n(Stop 2)"], fontsize=9.5)
    for r in range(4):
        for c in range(4):
            val = mat[r, c]
            txt_color = "white" if val > 310 else "#1A1A1A"
            tag = ""
            if (r, c) == (1, 2):
                tag = "\n★ 全局最优"
                rect = mpatches.Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, fill=False, edgecolor="#0B6E4F", lw=3.0)
                ax.add_patch(rect)
            elif (r, c) == (3, 1):
                tag = "\n[X] Order A (+40%)"
                rect = mpatches.Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, fill=False, edgecolor=C_BLUE, lw=2.5, ls="--")
                ax.add_patch(rect)
            elif (r, c) == (0, 2):
                tag = "\n[X] Order B (+91%)"
                rect = mpatches.Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, fill=False, edgecolor=C_PURPLE, lw=2.5, ls=":")
                ax.add_patch(rect)
            ax.text(
                c, r, f"{val:.1f} µs\n{regs_cta[r][c]}{tag}",
                ha="center", va="center", fontsize=8.3, fontweight="bold" if tag else "normal", color=txt_color
            )
    ax.set_title("(a) Exp 4：零溢出 4×4 Layout × Pipeline 物理鞍点 (BF16 Gated GEMM)", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=8)

    # ------------------------------------------------------------------
    # Panel B: Exp 1A & 1B Stop-Point & Direction Reversal
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    x_pos = np.arange(4)
    vals_1a = [220.76, 114.84, 39.87, 39.63]
    colors_1a = [C_GRAY, C_ORANGE, C_BLUE, C_TEAL]
    bars = ax.bar(x_pos, vals_1a, width=0.55, color=colors_1a, edgecolor="white", linewidth=1.2)
    for b, v in zip(bars, vals_1a):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.1f} µs", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#222")
    ax.annotate("单级思维慢 2.90×!", xy=(1, 132), xytext=(1.55, 182),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.6),
                fontsize=9.5, fontweight="bold", color=C_RED)
    ax.annotate("SMEM 槽顺手免费吸收\n≈ HBM 离线重排 (1.01×)", xy=(3, 55), xytext=(1.70, 108),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.6),
                fontsize=9.0, fontweight="bold", color="#0F6B5C",
                bbox=dict(boxstyle="round,pad=0.3", fc="#E8F7F4", ec=C_TEAL, lw=1.0))
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["Native\nRowTrans", "StopAtLoad\n(单级G2R)", "Full HBM\nPrepack", "SMEM Bridge\n(Stop 1a, s=3)"], fontsize=9.2)
    ax.set_ylabel("延迟 (µs，越低越好)", fontsize=10)
    ax.set_ylim(0, 260)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("(b) Exp 1A：流水深度改变最优停止点 (s=3 SMEM Bridge 快 2.90×)", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=8)

    # ------------------------------------------------------------------
    # Panel C: Exp 2B MLA Fan-Out Blocking cp.async (s=1..4)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    stages = [1, 2, 3, 4]
    native_fanout = [143.92, 143.95, 143.88, 143.90]  # async_cp=0 stalled across all stages
    decoupled_clean = [146.40, 108.50, 91.45, 91.06]
    ax.plot(stages, native_fanout, marker="o", lw=2.6, ms=8, color=C_RED, label="Native FanOut (冲突致 cp.async=0，全线停滞)")
    ax.plot(stages, decoupled_clean, marker="s", lw=2.6, ms=8, color=C_TEAL, label="Decoupled SharedStage (解耦后解锁 4-stage 异步)")
    for s, v1, v2 in zip(stages, native_fanout, decoupled_clean):
        ax.text(s, v1 + 3.2, f"{v1:.1f}", ha="center", va="bottom", fontsize=9, color=C_RED, fontweight="bold")
        ax.text(s, v2 - 6.5, f"{v2:.1f}", ha="center", va="top", fontsize=9, color="#0F6B5C", fontweight="bold")
    ax.annotate("s=1 时 Native 反而快\n但 s=4 解耦提速 1.58×!", xy=(4, 91.1), xytext=(2.25, 120),
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.6),
                fontsize=9.5, fontweight="bold", color=C_NAVY,
                bbox=dict(boxstyle="round,pad=0.35", fc="#EEF3FA", ec=C_BLUE, lw=1.0))
    ax.set_xticks(stages)
    ax.set_xticklabels([f"num_stages={s}" for s in stages], fontsize=9.5)
    ax.set_ylabel("延迟 (µs，越低越好)", fontsize=10)
    ax.set_ylim(75, 165)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", fontsize=8.8, frameon=True)
    ax.set_title("(c) Exp 2B：FP8 MLA 扇出冲突阻断异步拷贝（解耦后 s=4 提速 1.58×）", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=8)

    # ------------------------------------------------------------------
    # Panel D: Exp 3A FP8 FA3 HD256 RS vs SS Reversal
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    cats = ["Serial (d=1)\n无流水重叠", "Pipeline d=2\n无 setmaxnreg", "Pipeline d=2\n+ setmaxnreg"]
    rs_vals = [692.97, 616.70, 749.62]
    ss_vals = [1179.24, 609.10, 590.18]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, rs_vals, w, color=C_ORANGE, label="paired_rs (P 放寄存器)", edgecolor="white")
    b2 = ax.bar(x + w / 2, ss_vals, w, color=C_BLUE, label="paired_ss (P 放 SMEM)", edgecolor="white")
    for bars_g, col in [(b1, "#A84E0B"), (b2, C_NAVY)]:
        for b in bars_g:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 18, f"{h:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=col)
    ax.annotate("Serial 时 RS 快 +67%", xy=(0 - w / 2, 745), xytext=(0.45, 920),
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.5), fontsize=9.0, fontweight="bold", color="#A84E0B",
                bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7EE", ec=C_ORANGE, lw=0.8))
    ax.annotate("★ 全局最优 SS+reg\n590.2 µs (反转!)", xy=(2 + w / 2, 635), xytext=(1.62, 1020),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.8, connectionstyle="arc3,rad=-0.12"),
                fontsize=9.0, fontweight="bold", color="#0F6B5C",
                bbox=dict(boxstyle="round,pad=0.3", fc="#E8F7F4", ec=C_TEAL, lw=1.0))
    ax.annotate("RS 加 _reg 溢出恶化!", xy=(2 - w / 2, 795), xytext=(0.95, 845),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.5), fontsize=8.8, fontweight="bold", color=C_RED)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.5)
    ax.set_ylabel("延迟 (µs，越低越好)", fontsize=10)
    ax.set_ylim(0, 1340)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", fontsize=9.0, frameon=True)
    ax.set_title("(d) Exp 3A：FP8 FA3 HD256 寄存器-SMEM 跷跷板反转 (Order A/B 均陷入次优)", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=8)

    out = OUT_DIR / "fig1_predev_coupling_evidence.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)
    return out


def generate_fig2_architecture() -> Path:
    """Figure 2: Clean 5-Layer Symmetric Architecture Diagram of LayPipe."""
    fig, ax = plt.subplots(figsize=(16.0, 9.2), dpi=300, facecolor="white")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9.4)
    ax.axis("off")

    # Title banner
    ax.text(8.0, 9.05, "LayPipe：基于扩展 GF(2) 布局代数与灰盒贝叶斯的对称式 Layout × Pipeline 联合编译架构",
            ha="center", va="center", fontsize=15.5, fontweight="bold", color=C_NAVY)
    ax.text(8.0, 8.68, "Clean-Slate Symmetric JointIR  |  零算子特例  |  上游 TileLang 零侵入 (TILELANG_DIRTY = 0)",
            ha="center", va="center", fontsize=10.5, color=C_GRAY)

    def draw_box(x, y, w, h, title, body, fc, ec, title_color=None, lw=2.0, title_fs=11.0, body_fs=8.8):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14", fc=fc, ec=ec, lw=lw)
        ax.add_patch(box)
        tc = title_color or ec
        ax.text(x + 0.18, y + h - 0.24, title, ha="left", va="top", fontsize=title_fs, fontweight="bold", color=tc)
        ax.text(x + 0.18, y + h - 0.56, body, ha="left", va="top", fontsize=body_fs, color="#243040", linespacing=1.35)

    def draw_arrow(x1, y1, x2, y2, color=C_NAVY, lw=2.0, style="-|>", rad=0.0, label="", lx=None, ly=None, lcol=None):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=15,
                              color=color, lw=lw, connectionstyle=f"arc3,rad={rad}")
        ax.add_patch(arr)
        if label:
            ax.text(lx if lx is not None else (x1 + x2) / 2, ly if ly is not None else (y1 + y2) / 2,
                    label, ha="center", va="center", fontsize=8.5, fontweight="bold", color=lcol or color,
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=lcol or color, lw=0.9))

    # Row 1: Input & Layer 1
    draw_box(
        0.5, 7.15, 5.4, 1.22,
        "输入：标准行主序 TileLang / Tensor-Tile DSL",
        "• 与基线完全相同的算子源码（零人工改写 Scope/Layout）\n• 仅标注边界属性：static_weight / dynamic_act / output_abi",
        fc="#F2F5FA", ec=C_NAVY,
    )
    draw_box(
        6.55, 7.15, 8.95, 1.22,
        "Layer 1：零特例 TIR 数据流提取器  (laypipe/ir/tir_extractor.py)",
        "• 自动遍历 PrimFunc 构建 TileFlowGraph（区分循环内外边，杜绝循环不变缓冲重复计费）\n• 对称识别可迁移边：elem/dequant→WGMMA (SS↔RS) 与 GMEM→local.fragment→WGMMA (RS→SS TMA)\n• 自动检测多消费者 SMEM Fan-Out 边、转置读取边与跨 if/else 分支异构共享内存冲突",
        fc="#EAF2FC", ec=C_BLUE,
    )
    draw_arrow(5.98, 7.76, 6.47, 7.76, color=C_NAVY)

    # Row 2: Layer 2 (Left) & Layer 3 (Right) — SYMMETRIC CO-DESIGN
    draw_box(
        0.5, 4.95, 7.15, 1.80,
        "Layer 2：扩展 GF(2) 布局代数 + 有界置换传播 BPP  (algebra/ & bpp/)",
        "• 亚字节位 b(-1) + 非 2 幂外步长混合矩阵（统一表达 FP16/BF16/FP8/INT4/MoE Scale）\n• Anchor-First 128-bit 最宽粒度初始化（替代 TileLang 遇冲突即崩溃的 BFS 推断）\n• 分级拷贝吸收探测器：精确量化 TMA / cp.async / LDSM.T / LOP3 / Bank Conflict 跌级代价\n• 停止点联合枚举：Stop 0 (Cvt) / Stop 1a (SMEM Bridge) / Stop 1b (G2R) / Stop 2 (Prepack HBM)\n• 下游 Store Coalescing 闭合检验：防止写回变窄，负收益自动安全回退",
        fc="#E9F7F4", ec=C_TEAL,
    )
    draw_box(
        8.35, 4.95, 7.15, 1.80,
        "Layer 3：对称联合构造器 & 物理一致性校验  (schedule/)",
        "• 一等联合中间表示 JointPlan = (NodeState, CarrierSpec, ScheduleTopology)\n• 正交解耦流水深度 d 与 Hopper Warp Specialization（可主动关闭短循环误开的 Auto-WS）\n• 联合枚举：RS↔SS Scope × 深度 d × WS (1P1C/1P2C/1P3C) × setmaxnreg × AsyncWG\n• UnifiedVerifier 强物理约束校验：\n   ① 227 KiB SMEM 墙  ② 128r 2-CTA 悬崖  ③ WGMMA RF 预算  ④ 异步契约 & 死锁检查",
        fc="#FEF5EC", ec=C_ORANGE, body_fs=8.4,
    )
    draw_arrow(8.2, 7.12, 4.3, 6.80, color=C_BLUE, rad=0.0)
    draw_arrow(11.6, 7.12, 11.9, 6.80, color=C_BLUE, rad=0.0)
    draw_arrow(7.70, 5.80, 8.30, 5.80, color=C_NAVY, style="<|-|>", lw=2.4, label="对称耦合", lx=8.0, ly=6.28)

    # Row 3: Layer 4 (Tuner)
    draw_box(
        0.5, 2.75, 11.8, 1.72,
        "Layer 4：三阶段多保真灰盒联合调优引擎  (tuner/ + csrc/maxplus_pruner.cc)",
        "  [Stage 1] C++17 6 工况区间 Max-Plus (MCM) ε-帕累托剪枝：按 6 组真实硬件带宽/延迟锚点保底剪枝，杜绝固定 τ 误杀\n  [Stage 2] 并行 ptxas-First 硬件闸门：零 GPU 执行前即淘汰 STACK>0 溢出与 CTA/SM 并发断崖方案\n  [Stage 3] 在线物理标定灰盒 BO (Matern-5/2 ARD GP + 10 类对称耦合变异)：自动跨越 Exp 3A/Exp 4 鞍点，支持 (BM,BN,BK) 联合搜索",
        fc="#F4EFFA", ec=C_PURPLE, body_fs=8.5,
    )
    draw_arrow(10.6, 4.90, 9.6, 4.54, color=C_ORANGE, label="合法候选池", lx=11.35, ly=4.72)
    draw_arrow(4.6, 4.54, 4.6, 4.90, color=C_PURPLE, label="10 类对称耦合变异", lx=2.65, ly=4.72)

    # Row 4: Layer 5 (Deterministic C++ Lowering & Dual Codegen)
    draw_box(
        0.5, 0.35, 11.8, 1.92,
        "Layer 5：确定性零侵入 C++ TIR Lowering 与双产物生成  (csrc/tilelang_passes/ & backends/)",
        "• ApplyLayPipePlanPass (零侵入插件，TILELANG_DIRTY=0)：\n   ① 对称 RS↔SS Scope 迁移（W4A16 SS→RS 消除 SMEM；FusedMoE RS→SS 解锁 TMA+WS）\n   ② 代数 GEMM 对偶 (C^T=B^T·A^T → wgmma_rs) + TVectorizable half2 SIMD 快速反量化（零 vec=2 告警）\n   ③ GF(2) 配对置换 Pass（安全救活原生崩溃的 Hopper FP8 FA3 wgmma_rs）+ if/else 分支 SMEM 自动克隆\n• ApplyPostWSAsyncWgmmaSchedulePass：FoldZeroFill + 循环旋转 (wg_wait=-1/1) 重叠 G2(k) 与 Softmax(k+1)\n• Dual Codegen：同步生成位级精确 main_kernel + 静态权重 repack_kernel（另配独立 PTX Backend B）",
        fc="#EDF4FA", ec=C_NAVY, lw=2.3, body_fs=8.45,
    )
    draw_arrow(6.4, 2.70, 6.4, 2.33, color=C_NAVY, lw=2.3, label="最优 JointPlan", lx=7.55, ly=2.51)

    # Right-side closed-loop hardware calibration & audit column
    draw_box(
        12.75, 0.42, 2.75, 4.11,
        "H100 实测与在线标定",
        "• 3-Seed 交错\n  Cold-L2 CUDA Graph\n• 1000× Bootstrap\n  95% 置信区间\n• 数值精度严格断言\n• compute-sanitizer\n  memcheck 0 错误\n\n回传真实硬件遥测：\n(latency, REG, Spill,\n SMEM, CTA/SM)\n→ 在线标定 TMA\n  物理先验模型",
        fc="#FDF2F2", ec=C_RED, lw=1.8, title_fs=10.5, body_fs=8.5,
    )
    draw_arrow(12.35, 1.35, 12.70, 1.35, color=C_RED, lw=2.0)
    draw_arrow(12.70, 3.65, 12.35, 3.65, color=C_RED, lw=2.0)

    out = OUT_DIR / "fig2_laypipe_architecture.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)
    return out


def generate_fig3_and_fig4_strongest(data_rows: List[Dict]) -> Tuple[Path, Path]:
    """Figure 3 (Absolute TFLOPS grouped bars) & Figure 4 (Speedup vs TL-Best / TL-Oracle / Triton)."""
    # Group into 2 subplots for Figure 3 so FP8 GEMM (~900 TF) doesn't squash Mamba/MLA (~120 TF)!
    ops_high = [r for r in data_rows if max(r["lp_tf"], r["triton_tf"] or 0, r["tl_oracle_tf"]) >= 340.0]
    ops_mid = [r for r in data_rows if max(r["lp_tf"], r["triton_tf"] or 0, r["tl_oracle_tf"]) < 340.0]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16.0, 10.2), dpi=300, facecolor="white", gridspec_kw={"height_ratios": [1.15, 1.0]})
    fig.suptitle(
        "12 个真实算子 H100「最强 vs 最强」绝对吞吐对比（同 Tile+Consumer 前端空间，Cold-L2 + 95% CI）",
        fontsize=15.5, fontweight="bold", color=C_NAVY, y=0.975,
    )

    def _plot_group(ax, subset, title, ymax_pad=1.18):
        n = len(subset)
        x = np.arange(n)
        w = 0.20
        tl_def = [r["tl_default_tf"] for r in subset]
        tl_ora = [r["tl_oracle_tf"] for r in subset]
        tri = [r["triton_tf"] or 0.0 for r in subset]
        lp = [r["lp_tf"] for r in subset]

        b1 = ax.bar(x - 1.5 * w, tl_def, w, color="#9AA9B8", label="TileLang-Best (最优Tile, 默认编译器)", edgecolor="white")
        b2 = ax.bar(x - 0.5 * w, tl_ora, w, color=C_BLUE, label="TileLang-Oracle (+最优 num_stages)", edgecolor="white")
        b3 = ax.bar(x + 0.5 * w, tri, w, color=C_ORANGE, label="Triton-Best (3.7.1 Hopper TMA+WS)", edgecolor="white")
        b4 = ax.bar(x + 1.5 * w, lp, w, color=C_TEAL, label="LayPipe-Best (同源码+同Tile空间+联合优化)", edgecolor="white")

        for bars, bold in [(b1, False), (b2, False), (b3, False), (b4, True)]:
            for b in bars:
                h = b.get_height()
                if h <= 0:
                    continue
                ax.text(
                    b.get_x() + b.get_width() / 2, h + max(lp + tri) * 0.014,
                    f"{h:.0f}", ha="center", va="bottom",
                    fontsize=8.2 if not bold else 8.8,
                    fontweight="bold" if bold else "normal",
                    color="#0B5D4F" if bold else "#333",
                )
        labels = [f"{r['operator']}\n({r['short_tag']})" for r in subset]
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.2)
        ax.set_ylabel("实测算力 (TFLOPS，越高越好)", fontsize=10.5)
        ax.set_ylim(0, max(max(lp), max(tri), max(tl_ora)) * ymax_pad)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=C_NAVY, loc="left", pad=6)

    _plot_group(ax1, ops_high, "(a) 高算力密集组：Attention / GQA / FusedMoE / GEMM / Conv2D (350–900 TFLOPS)", 1.18)
    ax1.legend(loc="upper left", ncol=4, fontsize=9.0, frameon=True)
    _plot_group(ax2, ops_mid, "(b) 访存与反量化受限组：W4A16 / DeepSeek FP8-KV MLA / Mamba-2 SSD (80–200 TFLOPS)", 1.20)

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.945])
    out3 = OUT_DIR / "fig3_strongest_tflops.png"
    fig.savefig(out3, dpi=300)
    plt.close(fig)
    print("Saved", out3)

    # Figure 4: Normalized Speedup Bar Chart (vs TL-Best, vs TL-Oracle, vs Triton-Best)
    fig, ax = plt.subplots(figsize=(16.0, 6.8), dpi=300, facecolor="white")
    n = len(data_rows)
    x = np.arange(n)
    w = 0.26
    sp_def = [r["sp_vs_tl_default"] for r in data_rows]
    sp_ora = [r["sp_vs_tl_oracle"] for r in data_rows]
    sp_tri = [r["sp_vs_triton"] for r in data_rows]

    b1 = ax.bar(x - w, sp_def, w, color="#6E92C6", label="vs TileLang-Best (默认编译器)", edgecolor="white")
    b2 = ax.bar(x, sp_ora, w, color=C_TEAL, label="vs TileLang-Oracle (+最优 num_stages)", edgecolor="white")
    b3 = ax.bar(x + w, sp_tri, w, color=C_ORANGE, label="vs Triton-Best (3.7.1 Hopper TMA+WS)", edgecolor="white")

    ax.axhline(1.0, color=C_RED, ls="--", lw=1.4, alpha=0.85, label="1.00× 持平基线")
    # Vertical separator between 9 compiler-gain ops and 3 single-GEMM/Conv control ops
    ax.axvline(8.5, color=C_GRAY, ls=":", lw=1.6)
    ax.text(4.0, 1.84, "← 存在结构性 Layout / Scope / WS / 多GEMM 耦合（LayPipe 纯编译器净加速显著）",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color="#0F6B5C",
            bbox=dict(boxstyle="round,pad=0.28", fc="#E8F7F4", ec=C_TEAL, lw=0.9))
    ax.text(10.0, 1.84, "无冲突单GEMM对照组\n(vs Oracle = 1.00×) →",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_GRAY,
            bbox=dict(boxstyle="round,pad=0.28", fc="#F3F5F8", ec=C_GRAY, lw=0.9))

    for bars, col in [(b1, C_NAVY), (b2, "#0B5D4F"), (b3, "#A84E0B")]:
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.025, f"{h:.2f}×",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    ax.set_xticks(x)
    ax.set_xticklabels([r["short_name"] for r in data_rows], fontsize=9.0, rotation=15, ha="right")
    ax.set_ylabel("LayPipe 加速比（高于 1.00× 为胜出）", fontsize=10.5)
    ax.set_ylim(0, 2.04)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=4, fontsize=9.2, frameon=True)
    ax.set_title("LayPipe 相对三大最强基线的纯编译器净加速比汇总（全部 12 算子零缺失）", fontsize=14.0, fontweight="bold", color=C_NAVY, pad=34)

    plt.tight_layout()
    out4 = OUT_DIR / "fig4_speedup_summary.png"
    fig.savefig(out4, dpi=300)
    plt.close(fig)
    print("Saved", out4)
    return out3, out4


def generate_fig5_causal_ablation() -> Path:
    """Figure 5: 6-family live H100 step-by-step causal component ablation."""
    families = [
        (
            "FP16 FA3 D=128 (累计 2.84×)",
            ["0. bshd 1WG\n(1736B spill)", "1. +2WG d=2\n(+91.1%)", "2. +WS1P2C SS\n(+9.7%, 0 spill)", "3. +RS RegDir\n(+18.5%=bhsd)", "4. +PostWS\nAsyncWG (+14.3%)"],
            [144.2, 275.5, 302.1, 358.1, 409.2],
            [C_GRAY, "#7EA6D8", C_BLUE, C_ORANGE, C_TEAL],
        ),
        (
            "FP8 FA3 D=128 (原生RS崩溃→546 TF)",
            ["0. SS NoWS d3\n(840B spill)", "1. +WS1P2C d2\n(+17.5%, 0 spill)", "2. +GF(2)配对RS\n(+15.2%)", "3. +PostWS\nAsyncWG (+3.4%)", "4. +Tile128×256\n(+2.5%)"],
            [380.4, 447.2, 515.2, 532.5, 545.7],
            [C_GRAY, C_BLUE, C_PURPLE, C_ORANGE, C_TEAL],
        ),
        (
            "W4A16 2048³ (累计 3.56×)",
            ["0. Vanilla SS\n(240r)", "1. +代数对偶RS\n(+234.8%, 95r)", "2. +half2 SIMD\n(+5.4%, 84r)", "3. +d=3 Ring\n(+0.9%, 80r)"],
            [48.2, 161.3, 170.0, 171.5],
            [C_GRAY, C_PURPLE, C_ORANGE, C_TEAL],
        ),
        (
            "FusedMoE 2048³ (累计 2.79×)",
            ["0. 官方 RS d=1\n(208r)", "1. +RS→SS TMA\n(+47.3%)", "2. +d=3 Ring\n(+37.7%, 166r)", "3. +WS1P2C\n(+37.8%, 168r)"],
            [125.3, 184.5, 254.1, 350.1],
            [C_GRAY, C_BLUE, C_ORANGE, C_TEAL],
        ),
        (
            "Mamba-2 State (关误开WS→1.78×)",
            ["0. 官方 AutoWS\n(240r)", "1. 关WS→1WG\n(+73.7%, 98r!)", "2. 仅改Tile d2\n(-3.9% 非单调)", "3. +d=4 Ring\n(+6.5% 反超)"],
            [69.2, 120.2, 115.5, 123.0],
            [C_GRAY, C_TEAL, C_RED, C_BLUE],
        ),
        (
            "Conv2D Im2Col (WS×d 强耦合→1.88×)",
            ["0. 官方 64×128\n(d=3)", "1. +Tile128×128\nNoWS (+75.3%)", "2. 仅开WS d=2\n(-12.3% 倒退!)", "3. +d=4 TMA\n(+22.5% 反超)"],
            [185.2, 324.6, 284.8, 348.8],
            [C_GRAY, C_BLUE, C_RED, C_TEAL],
        ),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.2, 9.2), dpi=300, facecolor="white")
    fig.suptitle(
        "6 大算子家族 H100 因果逐项消融：精确拆解每一项通用编译器 Pass 的性能来源",
        fontsize=16, fontweight="bold", color=C_NAVY, y=0.975,
    )

    for ax, (title, labels, vals, cols) in zip(axes.flat, families):
        x = np.arange(len(vals))
        bars = ax.bar(x, vals, width=0.58, color=cols, edgecolor="white", lw=1.2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#222")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.0)
        ax.set_ylabel("TFLOPS", fontsize=9.5)
        ax.set_ylim(0, max(vals) * 1.18)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=10.8, fontweight="bold", color=C_NAVY, pad=6)

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.94])
    out5 = OUT_DIR / "fig5_causal_ablation.png"
    fig.savefig(out5, dpi=300)
    plt.close(fig)
    print("Saved", out5)
    return out5


if __name__ == "__main__":
    generate_fig1_predev_evidence()
    generate_fig2_architecture()
    generate_fig5_causal_ablation()
    merged_json = REPO_ROOT / "docs" / "strongest_12ops_h100.json"
    if merged_json.exists():
        rows = json.loads(merged_json.read_text())
        generate_fig3_and_fig4_strongest(rows)
    else:
        print("Waiting for /tmp/all_12ops_strongest_final.json to generate fig3 & fig4.")
