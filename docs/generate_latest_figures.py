"""Generate publication-grade 300-DPI figures for LayPipe Latest System README.

Reads live H100 measurements from `docs/latest_9ops_h100.json` and produces:
  1. docs/figures/fig_latest_9ops_benchmark.png  -- 9-Kernel LayPipe vs Triton vs TileLang (TFLOPS + Speedup)
  2. docs/figures/fig_latest_perf_sources.png    -- Hardware Telemetry (REG / SMEM) & Mechanism Attribution
  3. docs/figures/fig_latest_system_overview.png -- Latest 5-Stage + 3-Law Unified Architecture Overview
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

_FONT_CANDIDATES = [
    os.environ.get("LAYPIPE_FONT_PATH", ""),
    "/home/xiebaokang/tmp/tilelang_fa3_report_font/NotoSansSC.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]
_HAS_CJK_FONT = False
for _fp in _FONT_CANDIDATES:
    if _fp and Path(_fp).is_file():
        font_manager.fontManager.addfont(_fp)
        _prop = font_manager.FontProperties(fname=_fp)
        plt.rcParams["font.family"] = _prop.get_name()
        _HAS_CJK_FONT = True
        break
else:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Clean high-contrast academic colorblind-safe palette
C_NAVY = "#1B365D"
C_BLUE = "#2E6FBF"
C_SLATE = "#8FA0B5"
C_TEAL = "#159A82"
C_TEAL_DARK = "#0B5E50"
C_ORANGE = "#E87A24"
C_ORANGE_DARK = "#9E4B0C"
C_PURPLE = "#6F4E9F"
C_RED = "#C93B3B"
C_GRAY = "#5C6B7A"


def generate_benchmark_figure(rows: List[Dict]) -> Path:
    """Figure 1: 9-Kernel H100 Performance Comparison (TFLOPS + Speedup vs TileLang-Best & Triton-Best)."""
    fig = plt.figure(figsize=(16.5, 10.6), dpi=300, facecolor="white")
    fig.suptitle(
        "LayPipe 最新系统 H100 实测性能对比：LayPipe vs TileLang (最优调优) vs Triton 3.7.1 (最优调优)",
        fontsize=15.8,
        fontweight="bold",
        color=C_NAVY,
        y=0.975,
    )
    fig.text(
        0.5,
        0.942,
        "注：TileLang 基线为「用户手动指定 Buffer 层次 + 最优 (Tile, threads, num_stages)」；Triton 基线为最优 (Tile, warps, stages, TMA/WS)；Cold-L2 3-Seed CUDA Graph 实测",
        ha="center",
        va="center",
        fontsize=9.6,
        color=C_GRAY,
    )

    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.40, left=0.055, right=0.98, top=0.895, bottom=0.095)

    n = len(rows)
    x = np.arange(n)

    # ------------------------------------------------------------------
    # Panel (a): Absolute Throughput (TFLOPS)
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    w = 0.21
    tl_def = [r["tl_default_tf"] for r in rows]
    tl_best = [r["tl_best_tf"] for r in rows]
    tri_best = [r["triton_best_tf"] for r in rows]
    lp = [r["laypipe_tf"] for r in rows]

    b1 = ax1.bar(x - 1.5 * w, tl_def, w, color=C_SLATE, edgecolor="white", label="TileLang-Default (默认 d，用户指定 Buffer 层次)")
    b2 = ax1.bar(x - 0.5 * w, tl_best, w, color=C_BLUE, edgecolor="white", label="TileLang-Best (调优 Tile+d，用户指定 Buffer 层次)")
    b3 = ax1.bar(x + 0.5 * w, tri_best, w, color=C_ORANGE, edgecolor="white", label="Triton-Best (3.7.1 最优调优，含 TMA+WS)")
    b4 = ax1.bar(x + 1.5 * w, lp, w, color=C_TEAL, edgecolor="white", label="LayPipe (最新 5-Stage + 3-Law 联合编译)")

    ymax = max(max(lp), max(tri_best), max(tl_best)) * 1.18
    for bars, col, bold in [(b1, "#4A5A6A", False), (b2, C_NAVY, False), (b3, C_ORANGE_DARK, False), (b4, C_TEAL_DARK, True)]:
        for b in bars:
            h = b.get_height()
            if h <= 0:
                continue
            ax1.text(
                b.get_x() + b.get_width() / 2,
                h + ymax * 0.012,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.8 if not bold else 8.4,
                fontweight="bold" if bold else "normal",
                color=col,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{r['short_name']}\n({r['shape']})" for r in rows], fontsize=8.3)
    ax1.set_ylabel("实测算力 (TFLOPS，越高越好)", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax1.set_ylim(0, ymax)
    ax1.grid(axis="y", linestyle="--", alpha=0.38)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(loc="upper left", ncol=2, fontsize=8.9, frameon=True, framealpha=0.95)
    ax1.set_title("(a) 9 个代表性 Kernel 绝对算力对比（TFLOPS）", fontsize=11.8, fontweight="bold", color=C_NAVY, loc="left", pad=8)

    # ------------------------------------------------------------------
    # Panel (b): Speedup vs TileLang-Default, TileLang-Best, Triton-Best
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[1, 0])
    w2 = 0.25
    sp_def = [r["sp_vs_tl_default"] for r in rows]
    sp_tl = [r["sp_vs_tl_best"] for r in rows]
    sp_tri = [r["sp_vs_triton"] for r in rows]

    gmean_tl = math.exp(sum(math.log(max(v, 1e-6)) for v in sp_tl) / n)
    gmean_tri = math.exp(sum(math.log(max(v, 1e-6)) for v in sp_tri) / n)
    gmean_def = math.exp(sum(math.log(max(v, 1e-6)) for v in sp_def) / n)

    s1 = ax2.bar(x - w2, sp_def, w2, color="#7FA1CC", edgecolor="white", label=f"vs TileLang-Default (几何平均 {gmean_def:.2f}×)")
    s2 = ax2.bar(x, sp_tl, w2, color=C_TEAL, edgecolor="white", label=f"vs TileLang-Best (几何平均 {gmean_tl:.2f}×)")
    s3 = ax2.bar(x + w2, sp_tri, w2, color=C_ORANGE, edgecolor="white", label=f"vs Triton-Best (几何平均 {gmean_tri:.2f}×)")

    ax2.axhline(1.0, color=C_RED, linestyle="--", linewidth=1.5, alpha=0.85, label="1.00× 持平基线")
    smax = max(max(sp_def), max(sp_tl), max(sp_tri)) * 1.22
    for bars, col in [(s1, C_NAVY), (s2, C_TEAL_DARK), (s3, C_ORANGE_DARK)]:
        for b in bars:
            h = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2,
                h + smax * 0.015,
                f"{h:.2f}×",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color=col,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([r["short_name"] for r in rows], fontsize=9.0, fontweight="bold", color="#222")
    ax2.set_ylabel("LayPipe 净加速比 (高于 1.00× 为胜出)", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax2.set_ylim(0, smax)
    ax2.grid(axis="y", linestyle="--", alpha=0.38)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.9, frameon=True, framealpha=0.95)
    ax2.set_title("(b) LayPipe 相对三大基线的纯编译器净加速比", fontsize=11.8, fontweight="bold", color=C_NAVY, loc="left", pad=8)

    out = OUT_DIR / "fig_latest_9ops_benchmark.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)
    return out


def generate_perf_sources_figure(rows: List[Dict]) -> Path:
    """Figure 2: Hardware Resource Telemetry (REG & SMEM) Explaining LayPipe Performance Sources."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 6.2), dpi=300, facecolor="white")
    fig.suptitle(
        "性能来源实证：LayPipe 如何通过低开销 Layout 吸收与 Pipeline 联合优化改善硬件资源画像",
        fontsize=14.8,
        fontweight="bold",
        color=C_NAVY,
        y=0.975,
    )

    n = len(rows)
    x = np.arange(n)
    w = 0.27

    # Panel (a): Register usage per thread
    reg_tl = [max(0, r["tl_best_reg"]) for r in rows]
    reg_tri = [max(0, r["triton_best_reg"]) for r in rows]
    reg_lp = [max(0, r["laypipe_reg"]) for r in rows]

    b1 = ax1.bar(x - w, reg_tl, w, color=C_BLUE, edgecolor="white", label="TileLang-Best")
    b2 = ax1.bar(x, reg_tri, w, color=C_ORANGE, edgecolor="white", label="Triton-Best")
    b3 = ax1.bar(x + w, reg_lp, w, color=C_TEAL, edgecolor="white", label="LayPipe")
    ax1.axhline(128, color=C_RED, ls="--", lw=1.2, alpha=0.75, label="128 regs 2-CTA 悬崖参考线")
    for bars, col in [(b1, C_NAVY), (b2, C_ORANGE_DARK), (b3, C_TEAL_DARK)]:
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax1.text(b.get_x() + b.get_width() / 2, h + 4, f"{int(h)}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels([r["short_name"] for r in rows], fontsize=8.0, rotation=18, ha="right")
    ax1.set_ylabel("每线程寄存器数 (REG / thread)", fontsize=10.0, fontweight="bold", color=C_NAVY)
    ax1.set_ylim(0, max(max(reg_tl), max(reg_tri), max(reg_lp), 255) * 1.24)
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(loc="upper center", ncol=2, fontsize=8.4, frameon=True, framealpha=0.95)
    ax1.set_title("(a) 实测寄存器开销对比（压低短循环/反量化寄存器解锁高并发）", fontsize=11.0, fontweight="bold", color=C_NAVY, pad=8)

    # Panel (b): Dynamic SMEM footprint (KiB)
    smem_tl = [max(0, r["tl_best_smem"]) / 1024.0 for r in rows]
    smem_tri = [max(0, r["triton_best_smem"]) / 1024.0 for r in rows]
    smem_lp = [max(0, r["laypipe_smem"]) / 1024.0 for r in rows]

    s1 = ax2.bar(x - w, smem_tl, w, color=C_BLUE, edgecolor="white", label="TileLang-Best")
    s2 = ax2.bar(x, smem_tri, w, color=C_ORANGE, edgecolor="white", label="Triton-Best")
    s3 = ax2.bar(x + w, smem_lp, w, color=C_TEAL, edgecolor="white", label="LayPipe")
    ax2.axhline(227, color=C_RED, ls="--", lw=1.2, alpha=0.75, label="H100 227 KiB SMEM 容量墙")
    for bars, col in [(s1, C_NAVY), (s2, C_ORANGE_DARK), (s3, C_TEAL_DARK)]:
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax2.text(b.get_x() + b.get_width() / 2, h + 3.5, f"{h:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["short_name"] for r in rows], fontsize=8.0, rotation=18, ha="right")
    ax2.set_ylabel("动态共享内存占用 (KiB / CTA)", fontsize=10.0, fontweight="bold", color=C_NAVY)
    ax2.set_ylim(0, max(max(smem_tl), max(smem_tri), max(smem_lp), 230) * 1.24)
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(loc="upper left", ncol=2, fontsize=8.4, frameon=True, framealpha=0.95)
    ax2.set_title("(b) 实测 SMEM 占用对比（对偶/RS 省 SMEM，RS→SS 精准投入解锁 TMA+WS）", fontsize=11.0, fontweight="bold", color=C_NAVY, pad=8)

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    out = OUT_DIR / "fig_latest_perf_sources.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print("Saved", out)
    return out


def generate_system_overview_figure() -> Path:
    """Figure 3: Updated 5-Stage + 3-Law Unified LayPipe System Overview."""
    fig, ax = plt.subplots(figsize=(16.4, 9.6), dpi=300, facecolor="white")
    ax.set_xlim(0, 16.4)
    ax.set_ylim(0, 9.8)
    ax.axis("off")

    ax.text(
        8.2,
        9.45,
        "LayPipe 系统架构总览：基于三律统一传播与对称 JointIR 的 5-Stage 联合编译系统",
        ha="center",
        va="center",
        fontsize=15.5,
        fontweight="bold",
        color=C_NAVY,
    )
    ax.text(
        8.2,
        9.08,
        "Dual Frontend (TileLang TIR + Triton TTIR)  |  First-Principle 3-Law GF(2) Propagator  |  Hopper (sm_90a) & Ampere (sm_80) Native  |  TILELANG_DIRTY = 0",
        ha="center",
        va="center",
        fontsize=9.8,
        color=C_GRAY,
    )

    def box(x, y, w, h, title, body, fc, ec, tc=None, lw=2.1, tfs=11.2, bfs=8.7):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.07,rounding_size=0.14", fc=fc, ec=ec, lw=lw)
        ax.add_patch(p)
        ax.text(x + 0.16, y + h - 0.18, title, ha="left", va="top", fontsize=tfs, fontweight="bold", color=tc or ec)
        ax.text(x + 0.16, y + h - 0.50, body, ha="left", va="top", fontsize=bfs, color="#111827", linespacing=1.38)

    def arrow(x1, y1, x2, y2, col=C_NAVY, lw=2.2, style="-|>", label="", lx=None, ly=None):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=15, color=col, lw=lw)
        ax.add_patch(a)
        if label:
            ax.text(
                lx if lx is not None else (x1 + x2) / 2,
                ly if ly is not None else (y1 + y2) / 2,
                label,
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color=col,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, lw=1.0),
            )

    # Row 1: Stage 0 & Stage 1 (wrapped cleanly inside boxes!)
    box(
        0.3,
        7.18,
        7.65,
        1.65,
        "Stage 0：硬件画像 H + 双前端真实 Tile ELL 提升 (ir/ & ell.py)",
        "• 架构感知 ISA：Hopper wgmma (A∈{reg,smem}, B∈{smem})\n"
        "   vs Ampere mma.sync (100% Reg×Reg→Reg)\n"
        "• 双前端统一提升：TileLang TIR & Triton TTIR → 真实 Tile 尺寸\n"
        "   ELL（含 warp 维与亚字节位 b_-1）与对齐 HybridAddressMap\n"
        "• 自动标注默认存储域、RS↔SS 可迁移边与多消费者 Fan-Out",
        fc="#EAF2FC",
        ec=C_BLUE,
    )
    box(
        8.45,
        7.18,
        7.65,
        1.65,
        "Stage 1：纯 Anchor-First 布局推断 & 统一冲突割集 (initializer.py)",
        "• 从宽粒度硬件锚点出发，沿无损算子双向推导\n"
        "• 彻底废除旧版“真假冲突 / Orbit”前置切分，统一暴露全部\n"
        "   M_src ≠ M_dst 边为 ConflictEdge（支持 INT4/FP4/FP8/BF16）\n"
        "• 同步识别多消费者 SMEM Fan-Out 与跨形状多输入边，\n"
        "   全部零开销/高开销裁决统一收口至 Stage 2 三律引擎",
        fc="#EDF7F5",
        ec=C_TEAL,
    )
    arrow(8.02, 8.00, 8.38, 8.00, col=C_NAVY)

    # Row 2: Stage 2 (3-Law Unified Propagator + 5D Pareto)
    box(
        0.3,
        4.52,
        15.8,
        2.22,
        "Stage 2：三律统一三方向 BFS 传播器 & 5D 帕累托自动坍缩 (op_algebra.py & propagator.py)",
        "• 完整三方向传播：上游传播 (Dir 1)  |  下游传播 + Store Coalescing 闭合守卫 (Dir 2)  |  跨分支兄弟回折 (Dir 3：二元 Elem & 跨形状 MMA 收缩轴 P_K)\n"
        "• [Law 1 跨层解耦 T = R·W]  ① SMEM Swizzle + LDSM.T/LDS (stop1a)  ② 零 SMEM 直接 G2R / 0 开销 Load Warp 对齐 (stop1b)  ③ 静态权重 HBM 重排 (stop2)\n"
        "• [Law 2 同层滤子分解 T = T_intra_warp·T_coarse]  保持 128b LDG + 最小轮次 Warp-SHFL (stop1c，受 MIO 上限约束)  |  退化 0 轮纯寄存器重命名\n"
        "• [Law 3 算子语义不变群 G_op]  Reduce 归约轴核吸收  |  兄弟正面对消 (T·T^-1=I)  |  Hopper 双线性对偶 (AB)^T=B^T A^T (stop1d → FP4/INT4 WGMMA-RS)\n"
        "• 5D 硬件代价前沿 (comm, mem_d1, mem_d3, smem_tier, shfl_rounds)：零开销解 (0,0,0,0,0) 自动坍缩为唯一解（Stage 3 严格 ×1 零膨胀）",
        fc="#F2FAF8",
        ec=C_TEAL,
        lw=2.2,
        bfs=8.45,
    )
    arrow(12.25, 7.12, 12.25, 6.80, col=C_TEAL, label="统一 ConflictEdge 割集", lx=13.75, ly=6.96)

    # Row 3: Stage 3 (Symmetric Co-Search & Gray-Box BO)
    box(
        0.3,
        2.32,
        11.8,
        1.78,
        "Stage 3：对称三元 (Tile/Warps × Layout × Pipeline) 联合构造与灰盒调优 (schedule/ & tuner/)",
        "• SymmetricScheduleConstructor：联合枚举 5D Pareto 停止点 × 兄弟落点重定向 (e0→e1) × RS↔SS × 深度 d × WS 拓扑 (正交解耦) × AsyncWG\n"
        "• UnifiedVerifier 物理守恒律：SMEM 墙 (227 KiB H100 / 163 KiB A100)、128r 2-CTA 悬崖、setmaxnreg 守恒、async_cp 契约与死锁检查\n"
        "• 三段剪枝调优：① C++17 6-Regime 区间 Max-Plus (MCM) + Wave 量化 + MIO/SHFL 队列  ② ptxas-First 零溢出门控  ③ Matern-5/2 ARD 灰盒 BO",
        fc="#FEF6EE",
        ec=C_ORANGE,
        lw=2.1,
        bfs=8.45,
    )
    arrow(6.2, 4.46, 6.2, 4.16, col=C_ORANGE, label="5D Pareto 候选集 (含兄弟分支落点)", lx=8.4, ly=4.31)

    # Row 4: Stage 4 (Deterministic Zero-Invasion Lowering)
    box(
        0.3,
        0.18,
        11.8,
        1.72,
        "Stage 4：确定性零侵入多后端 Lowering 与 Dual Codegen (csrc/tilelang_passes/ & backends/)",
        "• Backend A — TileLang C++ 插件 (liblaypipe_tilelang.so，TILELANG_DIRTY = 0)：\n"
        "   ① 对称 RS↔SS 迁移 + 精准 Swizzle 注入   ② 代数 GEMM 对偶 (FP4/INT4 WGMMA-RS) + half2 SIMD 反量化   ③ ApplyFiltrationShflPass (__shfl_xor_sync)\n"
        "   ④ GF(2) 配对置换 Pass (救活 FP8 FA3 wgmma_rs)   ⑤ ApplyPostWSAsyncWgmmaSchedulePass (G2||Softmax 循环旋转)   ⑥ Dual Codegen (main + repack)\n"
        "• Backend C (TritonBackendC 确定性编译 + PTX/async_cp 遥测)   |   Backend B (独立 PTX 直出，支持 sm_80 / sm_90a)",
        fc="#EEF3FA",
        ec=C_NAVY,
        lw=2.2,
        bfs=8.25,
    )
    arrow(6.2, 2.26, 6.2, 1.96, col=C_NAVY, label="最优 JointPlan (u*, L*, P*)", lx=7.95, ly=2.11)

    # Right closed-loop hardware verification column
    box(
        12.50,
        0.22,
        3.60,
        3.86,
        "实机闭环标定与审计",
        "• 3-Seed 交错 Cold-L2\n  CUDA Graph 计时\n• 1000× Bootstrap\n  95% 置信区间\n• PyTorch FP32 精度审计\n• compute-sanitizer\n  memcheck 0 错误\n• 80/80 单元与端到端回归\n\n实时回传 ptxas / GPU 遥测：\n(Latency, REG, Spill,\n SMEM, CTA/SM, async_cp)\n→ 剪枝 async_cp=0 死坑\n→ 在线标定灰盒先验",
        fc="#FDF3F3",
        ec=C_RED,
        lw=1.9,
        tfs=10.8,
        bfs=8.5,
    )
    arrow(12.16, 1.05, 12.44, 1.05, col=C_RED)
    arrow(12.44, 3.22, 12.16, 3.22, col=C_RED)

    out = OUT_DIR / "fig_latest_system_overview.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print("Saved", out)
    return out


def generate_a100_benchmark_figure(rows: List[Dict]) -> Path:
    """Figure A100-1: 7-Kernel A100 (sm_80) Performance Comparison (TFLOPS + Speedup)."""
    zh = _HAS_CJK_FONT
    fig = plt.figure(figsize=(15.6, 10.4), dpi=300, facecolor="white")
    fig.suptitle(
        (
            "LayPipe 最新系统 A100 (sm_80) 实测性能对比：LayPipe vs TileLang (最优调优) vs Triton 3.7.1 (最优调优)"
            if zh
            else "LayPipe Latest System on NVIDIA A100-SXM4-80GB (sm_80): LayPipe vs TileLang-Best vs Triton 3.7.1-Best"
        ),
        fontsize=14.6 if not zh else 15.2,
        fontweight="bold",
        color=C_NAVY,
        y=0.975,
    )
    fig.text(
        0.5,
        0.942,
        (
            "注：A100 原生支持 7 个算子（自动跳过 2 个 FP8 算子：FP8 FA3 与 DeepSeek FP8-KV MLA）；TileLang/LayPipe 同网格零让子；Cold-L2 3-Seed CUDA Graph 实测"
            if zh
            else "7 A100-supported kernels (2 Hopper-only FP8 ops skipped: FP8 FA3 D=128 & DeepSeek FP8-KV MLA)  |  Identical Tile/Thread Grid  |  Cold-L2 3-Seed CUDA Graph"
        ),
        ha="center",
        va="center",
        fontsize=9.4,
        color=C_GRAY,
    )

    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.40, left=0.06, right=0.98, top=0.895, bottom=0.095)

    n = len(rows)
    x = np.arange(n)

    # Panel (a): Absolute Throughput (TFLOPS)
    ax1 = fig.add_subplot(gs[0, 0])
    w = 0.205
    tl_def = [r["tl_default_tf"] for r in rows]
    tl_best = [r["tl_best_tf"] for r in rows]
    tri_best = [r["triton_best_tf"] for r in rows]
    lp = [r["laypipe_tf"] for r in rows]

    b1 = ax1.bar(
        x - 1.5 * w, tl_def, w, color=C_SLATE, edgecolor="white",
        label="TileLang-Default (默认 d，用户指定 Buffer 层次)" if zh else "TileLang-Default (canonical d, user buffer hierarchy)",
    )
    b2 = ax1.bar(
        x - 0.5 * w, tl_best, w, color=C_BLUE, edgecolor="white",
        label="TileLang-Best (调优 Tile+d，用户指定 Buffer 层次)" if zh else "TileLang-Best (tuned Tile + threads + d, user hierarchy)",
    )
    b3 = ax1.bar(
        x + 0.5 * w, tri_best, w, color=C_ORANGE, edgecolor="white",
        label="Triton-Best (3.7.1 最优调优，A100 Pointer/cp.async)" if zh else "Triton-Best (3.7.1 tuned A100 pointer / cp.async)",
    )
    b4 = ax1.bar(
        x + 1.5 * w, lp, w, color=C_TEAL, edgecolor="white",
        label="LayPipe (最新 5-Stage + 3-Law 联合编译，Ampere 原生)" if zh else "LayPipe (5-Stage + 3-Law Unified Compiler, Ampere-native)",
    )

    ymax = max(max(lp), max(tri_best), max(tl_best)) * 1.24
    for bars, col, bold in [(b1, "#4A5A6A", False), (b2, C_NAVY, False), (b3, C_ORANGE_DARK, False), (b4, C_TEAL_DARK, True)]:
        for b in bars:
            h = b.get_height()
            if h <= 0:
                continue
            ax1.text(
                b.get_x() + b.get_width() / 2,
                h + ymax * 0.014,
                f"{h:.1f}" if h < 100 else f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=8.1 if not bold else 8.7,
                fontweight="bold" if bold else "normal",
                color=col,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{r['short_name']}\n({r['shape']})" for r in rows], fontsize=8.6)
    ax1.set_ylabel("实测算力 (TFLOPS，越高越好)" if zh else "Measured Throughput (TFLOPS, higher is better)", fontsize=10.3, fontweight="bold", color=C_NAVY)
    ax1.set_ylim(0, ymax)
    ax1.grid(axis="y", linestyle="--", alpha=0.38)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(loc="upper left", ncol=2, fontsize=8.8, frameon=True, framealpha=0.96)
    ax1.set_title(
        "(a) 7 个 A100 原生支持 Kernel 绝对算力对比（TFLOPS）" if zh else "(a) Absolute Throughput across 7 A100-Supported Kernels (TFLOPS)",
        fontsize=11.6, fontweight="bold", color=C_NAVY, loc="left", pad=8,
    )

    # Panel (b): Net Speedup vs TileLang-Default, TileLang-Best, Triton-Best
    ax2 = fig.add_subplot(gs[1, 0])
    w2 = 0.25
    sp_def = [r["sp_vs_tl_default"] for r in rows]
    sp_tl = [r["sp_vs_tl_best"] for r in rows]
    sp_tri = [r["sp_vs_triton"] for r in rows]

    gmean_tl = math.exp(sum(math.log(max(v, 1e-6)) for v in sp_tl) / n)
    gmean_tri = math.exp(sum(math.log(max(v, 1e-6)) for v in sp_tri) / n)
    gmean_def = math.exp(sum(math.log(max(v, 1e-6)) for v in sp_def) / n)

    s1 = ax2.bar(
        x - w2, sp_def, w2, color="#7FA1CC", edgecolor="white",
        label=f"vs TileLang-Default ({'几何平均' if zh else 'Geomean'} {gmean_def:.2f}x)",
    )
    s2 = ax2.bar(
        x, sp_tl, w2, color=C_TEAL, edgecolor="white",
        label=f"vs TileLang-Best ({'几何平均' if zh else 'Geomean'} {gmean_tl:.2f}x)",
    )
    s3 = ax2.bar(
        x + w2, sp_tri, w2, color=C_ORANGE, edgecolor="white",
        label=f"vs Triton-Best ({'几何平均' if zh else 'Geomean'} {gmean_tri:.2f}x)",
    )

    ax2.axhline(1.0, color=C_RED, linestyle="--", linewidth=1.5, alpha=0.85, label="1.00x 持平基线" if zh else "1.00x Parity Baseline")
    smax = max(max(sp_def), max(sp_tl), max(sp_tri)) * 1.24
    for bars, col in [(s1, C_NAVY), (s2, C_TEAL_DARK), (s3, C_ORANGE_DARK)]:
        for b in bars:
            h = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2,
                h + smax * 0.016,
                f"{h:.2f}x",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color=col,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([r["short_name"] for r in rows], fontsize=9.1, fontweight="bold", color="#222")
    ax2.set_ylabel("LayPipe 净加速比 (高于 1.00x 为胜出)" if zh else "LayPipe Speedup (>1.00x = Faster)", fontsize=10.3, fontweight="bold", color=C_NAVY)
    ax2.set_ylim(0, smax)
    ax2.grid(axis="y", linestyle="--", alpha=0.38)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.8, frameon=True, framealpha=0.96)
    ax2.set_title(
        "(b) LayPipe 相对三大基线的纯编译器净加速比（A100 sm_80）" if zh else "(b) LayPipe Net Compiler Speedup over TileLang & Triton Baselines (A100 sm_80)",
        fontsize=11.6, fontweight="bold", color=C_NAVY, loc="left", pad=8,
    )

    out = OUT_DIR / "fig_latest_7ops_a100_benchmark.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)
    return out


def generate_a100_perf_sources_figure(rows: List[Dict]) -> Path:
    """Figure A100-2: Hardware Resource Telemetry (REG & SMEM) on A100 (sm_80)."""
    zh = _HAS_CJK_FONT
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.2), dpi=300, facecolor="white")
    fig.suptitle(
        (
            "A100 (sm_80) 性能来源实证：寄存器与动态 SMEM 硬件资源画像对比"
            if zh
            else "A100 (sm_80) Performance Sources: Hardware Register & Dynamic SMEM Footprint Comparison"
        ),
        fontsize=14.2,
        fontweight="bold",
        color=C_NAVY,
        y=0.975,
    )

    n = len(rows)
    x = np.arange(n)
    w = 0.27

    # Panel (a): Register usage per thread
    reg_tl = [max(0, r["tl_best_reg"]) for r in rows]
    reg_tri = [max(0, r["triton_best_reg"]) for r in rows]
    reg_lp = [max(0, r["laypipe_reg"]) for r in rows]

    b1 = ax1.bar(x - w, reg_tl, w, color=C_BLUE, edgecolor="white", label="TileLang-Best")
    b2 = ax1.bar(x, reg_tri, w, color=C_ORANGE, edgecolor="white", label="Triton-Best")
    b3 = ax1.bar(x + w, reg_lp, w, color=C_TEAL, edgecolor="white", label="LayPipe")
    ax1.axhline(128, color=C_RED, ls="--", lw=1.3, alpha=0.78, label="128 regs 4-CTA/SM 参考线" if zh else "128 regs (high-occupancy cliff)")
    for bars, col in [(b1, C_NAVY), (b2, C_ORANGE_DARK), (b3, C_TEAL_DARK)]:
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax1.text(b.get_x() + b.get_width() / 2, h + 4.5, f"{int(h)}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels([r["short_name"] for r in rows], fontsize=8.4, rotation=14, ha="right")
    ax1.set_ylabel("每线程寄存器数 (REG / thread)" if zh else "Registers per Thread (REG / thread)", fontsize=10.0, fontweight="bold", color=C_NAVY)
    ax1.set_ylim(0, 330)
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(loc="upper center", ncol=2, fontsize=8.5, frameon=True, framealpha=0.96)
    ax1.set_title(
        "(a) 实测寄存器开销对比（FusedMoE 254→222r，GQA 186r vs Triton 255r）"
        if zh
        else "(a) Measured Register Footprint (FusedMoE 254->222r, GQA 186r vs Triton 255r)",
        fontsize=10.6, fontweight="bold", color=C_NAVY, pad=8,
    )

    # Panel (b): Dynamic SMEM footprint (KiB)
    smem_tl = [max(0, r["tl_best_smem"]) / 1024.0 for r in rows]
    smem_tri = [max(0, r["triton_best_smem"]) / 1024.0 for r in rows]
    smem_lp = [max(0, r["laypipe_smem"]) / 1024.0 for r in rows]

    s1 = ax2.bar(x - w, smem_tl, w, color=C_BLUE, edgecolor="white", label="TileLang-Best")
    s2 = ax2.bar(x, smem_tri, w, color=C_ORANGE, edgecolor="white", label="Triton-Best")
    s3 = ax2.bar(x + w, smem_lp, w, color=C_TEAL, edgecolor="white", label="LayPipe")
    ax2.axhline(163, color=C_RED, ls="--", lw=1.3, alpha=0.80, label="A100 163 KiB SMEM 容量墙" if zh else "A100 163 KiB SMEM Ceiling")
    ax2.axhline(81.5, color=C_PURPLE, ls=":", lw=1.4, alpha=0.85, label="A100 81.5 KiB 2-CTA 悬崖" if zh else "A100 81.5 KiB 2-CTA/SM Cliff")
    for bars, col in [(s1, C_NAVY), (s2, C_ORANGE_DARK), (s3, C_TEAL_DARK)]:
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax2.text(b.get_x() + b.get_width() / 2, h + 2.8, f"{h:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["short_name"] for r in rows], fontsize=8.4, rotation=14, ha="right")
    ax2.set_ylabel("动态共享内存占用 (KiB / CTA)" if zh else "Dynamic Shared Memory (KiB / CTA)", fontsize=10.0, fontweight="bold", color=C_NAVY)
    ax2.set_ylim(0, 218)
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(loc="upper center", ncol=2, fontsize=8.3, frameon=True, framealpha=0.96)
    ax2.set_title(
        "(b) 实测 SMEM 占用对比（FP4 Native-SR 26→10 KiB，GQA 48 KiB vs Triton 80 KiB）"
        if zh
        else "(b) Dynamic SMEM Footprint (FP4 Native-SR 26->10 KiB, GQA 48 vs Triton 80 KiB)",
        fontsize=10.6, fontweight="bold", color=C_NAVY, pad=8,
    )

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    out = OUT_DIR / "fig_latest_7ops_a100_perf_sources.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print("Saved", out)
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--a100-only", action="store_true", help="Only generate A100 figures")
    parser.add_argument("--h100-only", action="store_true", help="Only generate H100 & overview figures")
    parser.add_argument("--force", action="store_true", help="Regenerate CJK figures even without CJK font")
    args = parser.parse_args()

    if not args.a100_only:
        if _HAS_CJK_FONT or args.force:
            generate_system_overview_figure()
            h100_path = REPO_ROOT / "docs" / "latest_9ops_h100.json"
            if h100_path.exists():
                rows = json.loads(h100_path.read_text())
                generate_benchmark_figure(rows)
                generate_perf_sources_figure(rows)
            else:
                print(f"H100 JSON not found at {h100_path}; skipped H100 charts.")
        else:
            print("No CJK font detected; preserving existing Chinese H100/overview PNGs (pass --force to overwrite).")

    if not args.h100_only:
        a100_path = REPO_ROOT / "docs" / "latest_7ops_a100.json"
        if a100_path.exists():
            a100_rows = json.loads(a100_path.read_text())
            generate_a100_benchmark_figure(a100_rows)
            generate_a100_perf_sources_figure(a100_rows)
        else:
            print(f"A100 JSON not found at {a100_path}; skipped A100 charts.")
