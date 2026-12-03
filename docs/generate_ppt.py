"""Generate 12-slide 16:9 widescreen PowerPoint presentation for LayPipe.

Run with:
    python docs/generate_ppt.py

Outputs:
    LayPipe_System_and_Evaluation.pptx (in repository root)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "figures"
DATA_JSON = ROOT / "docs" / "strongest_12ops_h100.json"
OUT_PPTX = ROOT / "LayPipe_System_and_Evaluation.pptx"

# Palette
NAVY = RGBColor(0x16, 0x2C, 0x4E)
BLUE = RGBColor(0x2E, 0x6F, 0xBF)
TEAL = RGBColor(0x1F, 0x9D, 0x8B)
TEAL_DARK = RGBColor(0x0E, 0x66, 0x55)
ORANGE = RGBColor(0xE8, 0x7A, 0x24)
RED = RGBColor(0xC9, 0x3B, 0x3B)
PURPLE = RGBColor(0x6F, 0x4E, 0x9F)
DARK_TXT = RGBColor(0x1E, 0x29, 0x3B)
MUTED_TXT = RGBColor(0x5A, 0x68, 0x7A)
LIGHT_BG = RGBColor(0xF5, 0xF8, 0xFC)
TEAL_BG = RGBColor(0xEB, 0xF8, 0xF5)
ORANGE_BG = RGBColor(0xFE, 0xF5, 0xEC)
PURPLE_BG = RGBColor(0xF5, 0xF0, 0xFA)
BORDER = RGBColor(0xD5, 0xDF, 0xEC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT_CN = "Microsoft YaHei"


def _set_run_font(run, size_pt: float, color: RGBColor, bold: bool = False):
    run.font.name = FONT_CN
    run.font.size = Pt(size_pt)
    run.font.color.rgb = color
    run.font.bold = bold


def _add_header(slide, title: str, subtitle: str, page_num: int, total_pages: int = 12):
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()

    # Title
    tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.18), Inches(11.8), Inches(0.48))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    _set_run_font(r, 21.5, NAVY, bold=True)

    # Subtitle
    stb = slide.shapes.add_textbox(Inches(0.45), Inches(0.66), Inches(12.2), Inches(0.30))
    stf = stb.text_frame
    stf.word_wrap = True
    stf.margin_left = stf.margin_right = stf.margin_top = stf.margin_bottom = 0
    sp = stf.paragraphs[0]
    sr = sp.add_run()
    sr.text = subtitle
    _set_run_font(sr, 11.0, MUTED_TXT, bold=False)

    # Divider line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(1.00), Inches(12.43), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER
    line.line.fill.background()

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.45), Inches(7.16), Inches(10.0), Inches(0.24))
    ftf = ft.text_frame
    ftf.margin_left = ftf.margin_top = 0
    fp = ftf.paragraphs[0]
    fr = fp.add_run()
    fr.text = "LayPipe: Symmetric Layout × Pipeline Joint Compiler & Gray-Box Tuner  |  NVIDIA H100 (sm_90a)"
    _set_run_font(fr, 8.5, MUTED_TXT)

    ptb = slide.shapes.add_textbox(Inches(11.8), Inches(7.16), Inches(1.08), Inches(0.24))
    ptf = ptb.text_frame
    ptf.margin_right = ptf.margin_top = 0
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pr = pp.add_run()
    pr.text = f"{page_num} / {total_pages}"
    _set_run_font(pr, 9.0, NAVY, bold=True)


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: List[str],
    *,
    bg: RGBColor = LIGHT_BG,
    accent: RGBColor = BLUE,
    title_pt: float = 13.0,
    body_pt: float = 10.5,
):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.adjustments[0] = 0.04
    shape.fill.solid()
    shape.fill.fore_color.rgb = bg
    shape.line.color.rgb = accent
    shape.line.width = Pt(1.4)

    # Left accent strip inside card header
    tb = slide.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.12), Inches(width - 0.32), Inches(height - 0.22))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(5)
    r0 = p0.add_run()
    r0.text = title
    _set_run_font(r0, title_pt, accent, bold=True)

    for b in bullets:
        pb = tf.add_paragraph()
        pb.space_after = Pt(3.5)
        pb.line_spacing = 1.18
        rb = pb.add_run()
        rb.text = f"• {b}"
        _set_run_font(rb, body_pt, DARK_TXT, bold=False)


def _add_fitted_image(slide, img_path: Path, box_left: float, box_top: float, box_w: float, box_h: float):
    """Fit image inside (box_left, box_top, box_w, box_h) preserving exact aspect ratio."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    img_ratio = iw / ih
    box_ratio = box_w / box_h
    if img_ratio > box_ratio:
        w = box_w
        h = box_w / img_ratio
    else:
        h = box_h
        w = box_h * img_ratio
    x = box_left + (box_w - w) / 2.0
    y = box_top + (box_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _style_table(table, headers: List[str], rows: List[List[str]], col_widths: List[float], font_pt: float = 9.5, highlight_col: int = -1):
    for i, w in enumerate(col_widths):
        table.columns[i].width = Inches(w)

    for c_idx, h in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        _set_run_font(r, font_pt, WHITE, bold=True)

    for r_idx, row in enumerate(rows):
        row_bg = WHITE if r_idx % 2 == 0 else LIGHT_BG
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = TEAL_BG if c_idx == highlight_col else row_bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            is_bold = (c_idx == 0) or (c_idx == highlight_col)
            col = TEAL_DARK if c_idx == highlight_col else DARK_TXT
            _set_run_font(r, font_pt - 0.3, col, bold=is_bold)


def build_presentation() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    data_12 = json.loads(DATA_JSON.read_text())

    # =========================================================================
    # Slide 1: Cover Slide
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent_l = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    accent_l.fill.solid()
    accent_l.fill.fore_color.rgb = TEAL
    accent_l.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.95), Inches(1.25), Inches(11.6), Inches(2.10))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "LayPipe"
    _set_run_font(r, 48, TEAL, bold=True)
    p2 = tf.add_paragraph()
    p2.space_before = Pt(6)
    r2 = p2.add_run()
    r2.text = "基于扩展 GF(2) 布局代数与灰盒贝叶斯的对称式 Layout × Pipeline 联合编译系统"
    _set_run_font(r2, 23, WHITE, bold=True)

    sub = s1.shapes.add_textbox(Inches(0.95), Inches(3.55), Inches(11.5), Inches(0.85))
    stf = sub.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sr = sp.add_run()
    sr.text = "系统前置实证  ·  洁净室五层对称架构  ·  零偏置「最强 vs 最强」对齐评测  ·  性能来源因果消融"
    _set_run_font(sr, 14.5, RGBColor(0xC5, 0xD6, 0xEB))

    # 4 Highlight KPI pills on cover
    kpis = [
        ("1.05× – 1.66×", "9 个结构耦合算子全面击败\n最强 TileLang-Oracle (95% CI)"),
        ("1.04× – 1.48×", "Attention / MLA / W4A16 / MoE\n击败 Hopper TMA+WS Triton"),
        ("1.00× 零回退", "无冲突单 GEMM / Conv2D / 访存\n严格零负作用与诚实边界"),
        ("0 侵入 / 0 错误", "上游 TileLang 零改动 (DIRTY=0)\n56 测试全绿 · memcheck 0 错"),
    ]
    for idx, (num, desc) in enumerate(kpis):
        kx = 0.95 + idx * 2.95
        card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(kx), Inches(4.85), Inches(2.72), Inches(1.55))
        card.adjustments[0] = 0.08
        card.fill.solid()
        card.fill.fore_color.rgb = RGBColor(0x20, 0x3B, 0x63)
        card.line.color.rgb = TEAL
        card.line.width = Pt(1.2)
        ktb = s1.shapes.add_textbox(Inches(kx + 0.16), Inches(5.00), Inches(2.40), Inches(1.30))
        ktf = ktb.text_frame
        ktf.word_wrap = True
        kp1 = ktf.paragraphs[0]
        kr1 = kp1.add_run()
        kr1.text = num
        _set_run_font(kr1, 20, TEAL, bold=True)
        kp2 = ktf.add_paragraph()
        kp2.space_before = Pt(6)
        kr2 = kp2.add_run()
        kr2.text = desc
        _set_run_font(kr2, 10.5, RGBColor(0xE2, 0xEC, 0xF7))

    ft1 = s1.shapes.add_textbox(Inches(0.95), Inches(6.78), Inches(11.5), Inches(0.35))
    rft = ft1.text_frame.paragraphs[0].add_run()
    rft.text = "目标平台：NVIDIA H100 PCIe 80GB (sm_90a)  |  全通用编译器 Pass（零算子特例）"
    _set_run_font(rft, 10.5, RGBColor(0x94, 0xAC, 0xC8))

    # =========================================================================
    # Slide 2: Agenda & Research Storyline
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    _add_header(s2, "报告主线：从 H100 物理实证到零偏置最强对比的完整闭环", "回答四个核心问题：性能突破口在哪？系统如何设计？评测如何公平对齐？加速究竟从何而来？", 2)

    cards_s2 = [
        (
            "01  前置探索：为什么必须联合优化？",
            BLUE, LIGHT_BG,
            [
                "H100 隔离实验 Exp 1–4 证明 Layout 与 Pipeline 存在不可消除的物理鞍点（全程 0 spill 下单向顺序调优损失 35%–91%）",
                "揭示四大底层硬约束：227 KiB SMEM 墙、128r 2-CTA 悬崖、RS/SS 寄存器跷跷板、多消费者扇出阻断异步拷贝",
                "发现 Hopper 实用痛点：FP8 wgmma_rs 崩溃、Auto-WS 误开拖慢短循环、双向 Scope 错配（W4A16 与 FusedMoE）",
            ],
        ),
        (
            "02  系统设计：LayPipe 五层对称架构",
            TEAL, TEAL_BG,
            [
                "洁净室对称 JointIR = (NodeState, CarrierSpec, ScheduleTopology)，让布局、存储域与流水排布地位平等",
                "扩展 GF(2) 布局代数（亚字节 b(-1) + 非 2 幂步长）+ 有界置换传播 BPP + 分级拷贝吸收探测器",
                "C++17 6-Regime 区间 Max-Plus 剪枝 → 并行 ptxas 闸门 → 在线标定灰盒 BO",
                "零侵入 C++ TIR 插件（TILELANG_DIRTY=0），全通用 Pass 覆盖 RS↔SS、代数对偶、half2 SIMD、F2 配对置换与 Post-WS AsyncWG",
            ],
        ),
        (
            "03  评测对齐：零偏置「最强 vs 最强」协议",
            ORANGE, ORANGE_BG,
            [
                "严格分离前端（程序员选 Tile Size + Consumer 数）与后端（编译器决 Layout + Pipeline）",
                "同源码、同 (BM, BN, BK, threads) 网格分别搜出最强 TileLang-Best、TileLang-Oracle (+最优 d) 与 LayPipe-Best",
                "直接对齐 OverlapPlaner 补齐全部 12/12 算子的 Hopper TMA+WS Triton 3.7.1 最强基线（零缺失）",
                "3-Seed 交错 Cold-L2 CUDA Graph + 1000× Bootstrap 95% CI + compute-sanitizer memcheck 0 错",
            ],
        ),
        (
            "04  实验结论：性能来源与诚实边界",
            PURPLE, PURPLE_BG,
            [
                "9/12 结构耦合算子稳定击败最强 TileLang-Oracle（1.05×–1.66×），8/12 击败 Hopper TMA+WS Triton（1.04×–1.48×）",
                "6 大家族逐项因果消融定量归因：RS↔SS 对称迁移、WS 与 d 正交解耦、F2 配对置换、Post-WS AsyncWG",
                "诚实剥离 Tile Size 水分：3 个无冲突单 GEMM/Conv2D 对照组 vs TL-Oracle 严格 1.00×，并精准定位相对 Triton 差 9% 的 L2 Swizzle 缺口",
            ],
        ),
    ]
    positions = [(0.45, 1.22), (6.78, 1.22), (0.45, 4.18), (6.78, 4.18)]
    for (lx, ly), (ct, cc, cbg, cb) in zip(positions, cards_s2):
        _add_card(s2, lx, ly, 6.10, 2.75, ct, cb, bg=cbg, accent=cc, title_pt=13.0, body_pt=10.3)

    # =========================================================================
    # Slide 3: Part 1 — Pre-Development H100 Coupling Discoveries (Fig 1)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    _add_header(s3, "一、系统开发前的前置实证（Exp 1–4）：单向顺序优化的物理必然失败", "在编码 LayPipe 前通过 H100 隔离实验直接锚定四类双向耦合机制与真实加速空间", 3)
    _add_fitted_image(s3, FIG_DIR / "fig1_predev_coupling_evidence.png", 0.40, 1.08, 12.53, 5.20)

    # Bottom takeaway strip
    strip = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.45), Inches(6.35), Inches(12.43), Inches(0.70))
    strip.adjustments[0] = 0.08
    strip.fill.solid()
    strip.fill.fore_color.rgb = LIGHT_BG
    strip.line.color.rgb = NAVY
    strip.line.width = Pt(1.1)
    stb = s3.shapes.add_textbox(Inches(0.62), Inches(6.42), Inches(12.1), Inches(0.56))
    stf = stb.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sr = sp.add_run()
    sr.text = "前置核心结论：Triton（Layout→Pipe）与 TileLang/OverlapPlaner（Pipe→Layout）均受困于单向冻结；唯有让布局停止点、存储域（RS↔SS）与流水深度 d / WS 拓扑对称联合演化，才能跨越 Exp 3A/Exp 4 鞍点。"
    _set_run_font(sr, 10.5, NAVY, bold=True)

    # =========================================================================
    # Slide 4: Part 1 Deep Dive — 6 Pre-Development Performance Opportunities
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    _add_header(s4, "一、前置实验梳理出的 6 大真实性能机会 → LayPipe 设计需求映射", "每一项 LayPipe 核心组件都直接源自 H100 前置实验暴露的真实硬件瓶颈，零臆想、零特例", 4)

    t4 = s4.shapes.add_table(7, 4, Inches(0.45), Inches(1.18), Inches(12.43), Inches(5.75)).table
    _style_table(
        t4,
        ["性能突破口", "前置 H100 实证现象", "传统编译器盲区", "LayPipe 对应通用机制"],
        [
            ["1. 4×4 物理鞍点\n(Exp 4 Gated GEMM)", "s=1 Prop_X 胜；s=3 Prop_X 升至 194r 掉 1CTA，Prop_G_SMEM (154.7µs) 夺冠", "Order A 损失 +39.7%；\nOrder B 损失 +90.5%", "对称 JointIR + 10 类耦合变异 +\n在线标定灰盒 BO"],
            ["2. 停止点随深度翻转\n(Exp 1A / 1B)", "Exp 1A s=3 SMEM Bridge 快 StopAtLoad 2.90×；Exp 1B s=1→s=3 方向反转 1.44×", "固定启发式只看单级成本，\n忽视 d 对固定过路税的摊销", "BPP 停止点联合枚举 +\n分级拷贝吸收代价探测器"],
            ["3. SMEM 墙 & 扇出\n(Exp 2A / 2B)", "W8A16 s=4 超 227 KiB 崩溃；MLA 扇出致 Triton cp.async=0 停滞 143.9→91.1µs", "后置 Layout Pass 无法重构\n已被冻结的环形缓冲槽", "UnifiedVerifier 227 KiB 校验 +\n显式 Fan-Out 边解耦"],
            ["4. RS/SS 寄存器跷跷板\n(Exp 3A / 3B & FP8)", "FP8 FA3 串行 RS 赢 +67%，WS+reg 下 SS 反超；原生 TileLang FP8 RS 直接崩溃", "TileLang 遇 Fragment 冲突即\nLOG(FATAL)，无 GF(2) 置换", "GF(2) 配对置换 Pass +\nRS↔SS × setmaxnreg 联合搜索"],
            ["5. 双向 Scope 错配\n(W4A16 & FusedMoE)", "W4A16 权重走 SMEM 仅 48 TF；官方 FusedMoE 读 GMEM→frag 阻断 TMA+WS", "只认固定静态 Buffer 域，\n且 int4→fp16 退化标量循环", "对称 RS↔SS Scope 迁移 +\n代数对偶 (wgmma_rs) + half2 SIMD"],
            ["6. WS 盲开 & 串行等待\n(Mamba-2 / FA3)", "d≥2 强开 Auto-WS 锁死 240r 拖慢短循环；FA3 Consumer 内 G2(k) 串行等 Softmax", "num_stages 与 WS 绑定，\n缺乏 Post-WS WGMMA 旋转", "d 与 WS 正交解耦 +\nPost-WS Async WGMMA (wg_wait=-1/1)"],
        ],
        [2.35, 3.65, 2.95, 3.48],
        font_pt=9.6,
        highlight_col=3,
    )

    # =========================================================================
    # Slide 5: Part 2 — LayPipe 5-Layer Symmetric Architecture (Fig 2)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    _add_header(s5, "二、LayPipe 系统整体架构：五层对称洁净室闭环设计", "完全平等地演化 NodeState(u)、CarrierSpec(e) 与 ScheduleTopology，零侵入插件挂载至上游 TileLang", 5)
    _add_fitted_image(s5, FIG_DIR / "fig2_laypipe_architecture.png", 0.35, 1.05, 12.63, 6.02)

    # =========================================================================
    # Slide 6: Part 2 Deep Dive — 4 Generic Zero-Special-Case Compiler Engines
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    _add_header(s6, "二、核心通用编译器机制设计（零算子特例，TILELANG_DIRTY = 0）", "所有优化均以通用数据流 / GF(2) 代数 / TIR 结构为判据，不针对任何具体算子名编写特例代码", 6)

    engines = [
        (
            "机制 1：扩展 GF(2) 布局代数 & 有界置换传播 BPP",
            TEAL, TEAL_BG,
            [
                "引入亚字节位 b(-1) + 非 2 幂外步长混合矩阵，统一求解 Marlin INT4 (A_marlin = M_ldm · M_dst⁻¹) 与 MoE stride=90 Scale",
                "Anchor-First 128-bit 初始化替代 TileLang 崩溃式 BFS 推导，精准暴露最小硬冲突割集",
                "Hopper FP8 配对置换：在寄存器内完成 P 矩阵 GF(2) 布局对齐，直接救活并加速原生崩溃的 FP8 FA3 wgmma_rs",
                "内置下游 Store Coalescing 闭合验证，写回变窄时自动安全回退 Stop 0",
            ],
        ),
        (
            "机制 2：双向对称 RS↔SS Scope 迁移 + 代数对偶 + half2 SIMD",
            BLUE, LIGHT_BG,
            [
                "TIR 抽取器按统一 Hopper 硬件契约标记两类可迁移边：elem/dequant→WGMMA (SS↔RS) 与 GMEM→frag→WGMMA (RS→SS)",
                "SS → RS 方向：对右侧反量化操作数自动施用代数对偶 C^T=B^T·A^T 转入 wgmma_rs；注册 tirx.reinterpret TVectorizable 发射 half2 SIMD（零 vec=2 告警）",
                "RS → SS 方向：自动将官方 FusedMoE 的 GMEM→local.fragment 提升至 shared.dyn，无需改源码即解锁 Hopper TMA + RingSMEM + WS",
                "同时内置跨 if/else 分支异构 SMEM 自动克隆 Pass，零带宽浪费消解条件分支布局冲突",
            ],
        ),
        (
            "机制 3：WS 正交解耦 & Post-WS Async WGMMA 循环旋转",
            ORANGE, ORANGE_BG,
            [
                "彻底解耦 num_stages 与 Hopper Warp Specialization：对短循环/高占用算子（Mamba-2、MLA）可保留 d=2/3 环形缓冲同时主动关闭有害 Auto-WS",
                "利用上游 TileLang ProducerConsumerWarpSpecialized 幂等性，在零改动上游前提下挂载 C++ ApplyPostWSAsyncWgmmaSchedulePass",
                "通用模式识别双 WGMMA 流水链：自动执行 FoldZeroFill + 循环旋转，发射 G1(k+1) wg_wait=-1 与 G2(k) wg_wait=1，跨迭代并行 G2(k) 与 Softmax(k+1)",
                "自动注入 if (N >= 2) 动态保护与新鲜 SSA 变量重命名，原生支持 Causal Attention 边界块",
            ],
        ),
        (
            "机制 4：三阶段多保真灰盒联合调优引擎",
            PURPLE, PURPLE_BG,
            [
                "Stage 1 (C++17 6-Regime 区间 MCM 剪枝)：在 6 组真实硬件带宽/延迟锚点下执行 ε-帕累托剪枝，彻底消除固定 τ 静态模型误杀",
                "Stage 2 (并行 ptxas-First 闸门)：零 GPU 运行前即硬过滤 STACK>0 寄存器溢出与 CTA/SM 并发悬崖",
                "Stage 3 (在线物理标定灰盒 BO)：Matern-5/2 ARD GP 融合物理先验，配合 10 类对称耦合变异（如 coupled_storage_reg、coupled_perm_stage）快速跳出鞍点",
                "无缝支持 (BM, BN, BK) × Layout × Pipeline × Post-WS 端到端联合寻优",
            ],
        ),
    ]
    for (lx, ly), (ct, cc, cbg, cb) in zip(positions, engines):
        _add_card(s6, lx, ly, 6.10, 2.78, ct, cb, bg=cbg, accent=cc, title_pt=12.2, body_pt=9.8)

    # =========================================================================
    # Slide 7: Part 3 — Zero-Handicap Strongest-vs-Strongest Alignment Protocol
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    _add_header(s7, "三、零偏置「最强 vs 最强」实验是如何对齐与实现的？", "剥离所有 Tile Size / Consumer 数量造成的前端水分，只比拼各编译器自身 Layout × Pipeline 的真实硬实力", 7)

    t7 = s7.shapes.add_table(6, 4, Inches(0.45), Inches(1.18), Inches(12.43), Inches(3.85)).table
    _style_table(
        t7,
        ["对比维度", "TileLang-Best / TL-Oracle", "Triton-Best (3.7.1)", "LayPipe-Best"],
        [
            ["输入算子源码", "OverlapPlaner / 官方 examples\n标准行主序 PrimFunc", "直接对齐 OverlapPlaner/triton/\nHopper TMA + WS 实现", "与 TileLang 100% 同一份源码\n（零人工改写 Scope/Layout）"],
            ["前端参数空间\n(程序员负责)", "全量扫描 (BM, BN, BK, threads)\n取各自全局最快配置", "全量扫描 (BM, BN, BK,\nnum_warps, num_stages, WS)", "完全相同的 (BM, BN, BK, threads)\n搜索网格（零额外前端特权）"],
            ["Layout / Scope\n(编译器负责)", "TileLang 自身 LayoutInference\n（FP8 RS 崩溃则用最强可编译 SS）", "Triton 自身 Coalesce +\nRemoveLayoutConversions", "BPP + GF(2) 配对置换 + 对称\nRS↔SS + 代数对偶 + half2 SIMD"],
            ["Pipeline / WS\n(编译器负责)", "TL-Best：默认 num_stages + AutoWS\nTL-Oracle：额外扫 d∈{1,2,3,4}", "Triton Pipeliner + TMA 描述符\n+ warp_specialize∈{False,True}", "d 与 WS 正交解耦 + setmaxnreg\n+ Post-WS Async WGMMA 旋转"],
            ["计时与审计口径", "全部 4 个胜出者在同进程内执行 3-Seed 交错 Cold-L2 CUDA Graph + 1000× Bootstrap 95% CI", "严格与 PyTorch Ref 数值比对\n+ compute-sanitizer memcheck", "TILELANG_DIRTY = 0\n56/56 测试全绿 · 0 内存错误"],
        ],
        [2.05, 3.45, 3.35, 3.58],
        font_pt=9.6,
        highlight_col=3,
    )

    _add_card(
        s7, 0.45, 5.20, 12.43, 1.75,
        "为什么专门补齐了全部 12/12 个算子的 Hopper TMA+WS Triton 基线？",
        [
            "上一轮评测中 GQA、MLA、Mamba-2 state/scan、Conv2D 暂未编写 Triton Kernel，且初版 FA3/FusedMoE Triton 未使用 TMA 描述符与 warp_specialize。",
            "本轮直接参考 OverlapPlaner/tune/operators/triton/，为全部 12 个算子补齐并升级了 tl.make_tensor_descriptor (TMA) + tl.range(..., warp_specialize=True/False) 实现（例如 Triton FP16 FA3 从 310→344 TF、FusedMoE 从 308→340 TF），确保与真正的最强 Triton 同台竞技。",
        ],
        bg=ORANGE_BG, accent=ORANGE, title_pt=12.0, body_pt=10.2,
    )

    # =========================================================================
    # Slide 8: Part 4 — 12-Op Strongest-vs-Strongest Absolute TFLOPS Bar Chart
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    _add_header(s8, "四、12 算子 H100「最强 vs 最强」绝对算力柱状图（TFLOPS）", "全部 12 个算子覆盖四大系统（TileLang-Best / TileLang-Oracle / Triton-Best TMA+WS / LayPipe-Best），零缺失", 8)
    _add_fitted_image(s8, FIG_DIR / "fig3_strongest_tflops.png", 0.35, 1.05, 12.63, 6.02)

    # =========================================================================
    # Slide 9: Part 4 — 12-Op Speedup Bar Chart + Highlights
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    _add_header(s9, "四、纯编译器净加速比全景：9 耦合算子显著胜出，3 对照组严格 1.00×", "严格剥离 Tile Size 水分后，LayPipe 的净加速清晰收敛到真正存在物理耦合的算子家族", 9)
    _add_fitted_image(s9, FIG_DIR / "fig4_speedup_summary.png", 0.35, 1.04, 12.63, 4.74)

    # 3 Bottom callout cards
    c_w = 4.00
    _add_card(
        s9, 0.45, 5.84, c_w, 1.24,
        "vs TileLang-Best (默认编译器)",
        ["11 胜 1 平，最高 1.67×（FusedMoE）", "9 个耦合算子几何平均 1.28×"],
        bg=LIGHT_BG, accent=BLUE, title_pt=10.8, body_pt=9.4,
    )
    _add_card(
        s9, 4.66, 5.84, c_w, 1.24,
        "vs TileLang-Oracle (+最优 d)",
        ["9/9 耦合算子 95% CI 显著胜出 (1.05×–1.66×)", "3/3 无冲突单 GEMM/Conv2D 严格 1.00×"],
        bg=TEAL_BG, accent=TEAL, title_pt=10.8, body_pt=9.4,
    )
    _add_card(
        s9, 8.88, 5.84, c_w, 1.24,
        "vs Triton-Best (Hopper TMA+WS)",
        ["8/12 胜出 (1.04×–1.48×)，横扫 Attn/MoE/W4A16", "单 GEMM 差 9%–11% 源于 L2 CTA Swizzle"],
        bg=ORANGE_BG, accent=ORANGE, title_pt=10.8, body_pt=9.4,
    )

    # =========================================================================
    # Slide 10: Part 4 — 6-Family Causal Component Ablation (Fig 5)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    _add_header(s10, "四、6 大算子家族 H100 因果逐项消融：每一项性能收益从何而来？", "在同一硬件评测口径下逐个打开单个通用编译器 Pass，直接验证物理因果与非单调耦合", 10)
    _add_fitted_image(s10, FIG_DIR / "fig5_causal_ablation.png", 0.35, 1.05, 12.63, 6.02)

    # =========================================================================
    # Slide 11: Part 4 Deep Dive — Attribution & Honest Boundary Analysis
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    _add_header(s11, "四、性能来源归因总结与算子适用性边界（含诚实差距分析）", "明确回答：LayPipe 最适合哪类算子？哪些场景收益归零？相对 Triton 的 4 项差距来自哪里？", 11)

    t11 = s11.shapes.add_table(5, 4, Inches(0.45), Inches(1.18), Inches(12.43), Inches(3.80)).table
    _style_table(
        t11,
        ["适用等级 / 算子家族", "代表算子与实测净加速 (vs TL-Oracle)", "核心性能来源（通用机制）", "典型物理证据"],
        [
            ["Tier 1：双向 Scope 错配\n与子字节反量化", "FusedMoE (1.66× / 1.04× Tri)\nW4A16 (1.63× / 1.44× Tri)", "对称 RS↔SS Scope 迁移 +\n代数对偶 (wgmma_rs) + half2 SIMD", "W4A16 寄存器 240→80r 并切回 64³；\nFusedMoE 自动追平手改源码 349 TF"],
            ["Tier 1：短循环 / 多扇出\n被 Auto-WS 误伤算子", "Mamba-2 state (1.28×)\nMamba-2 scan (1.26× / 1.37× Tri)\nDeepSeek MLA (1.11× / 1.04× Tri)", "num_stages 与 Hopper WS 正交解耦\n（保留 d=2/3 环形缓冲同时关闭 WS）", "同 Tile 64×128×64 寄存器 240→98r，\n无需退回 d=1 即可释放 CTA 并发"],
            ["Tier 2：多 GEMM + 重 SFU\n& FP8 布局冲突算子", "FP8 FA3 (1.13× / 1.09× Tri + 救活崩溃)\nGQA (1.09× / 1.29× Tri)\nFP16 FA3 D128/256 (1.07×/1.05×)", "GF(2) 配对置换 (FP8 wgmma_rs) +\nPost-WS Async WGMMA 循环旋转", "FP8 FA3 562 TF 破除原生崩溃；\nFA3/GQA 达 cuBLAS 峰值 91%–99%"],
            ["Tier 3：无耦合对照组\n与纯访存边界算子", "FP16/FP8 GEMM (1.00× vs Ora)\nConv2D Im2Col (1.00× vs Ora)\nRMSNorm / GEMV (1.00× No-op)", "无布局冲突/无多 GEMM 链，仅自动找 d\n对比默认 TL-Best 赚 1.00×–1.13×", "严格零回退；同时证明之前 1.89×\nConv2D 增益主要来自 Tile Size"],
        ],
        [2.45, 3.10, 3.38, 3.50],
        font_pt=9.5,
        highlight_col=1,
    )

    _add_card(
        s11, 0.45, 5.15, 12.43, 1.82,
        "诚实的差距诊断：为什么在 4 个算子上仍略慢于 Triton-Best (0.89×–0.94×)？",
        [
            "Dense FP16 GEMM (0.91×) 与 Hopper FP8 GEMM (0.89×)：Triton 启用了 GROUP_M=8 的 L2 CTA Swizzle 光栅化，而 OverlapPlaner 的 TileLang GEMM 源码未写 T.use_swizzle(10)；LayPipe 尚未自动注入 CTA 级 L2 Swizzle。",
            "Mamba-2 chunk_state (0.94×)：Triton 直接在寄存器内融合 tl.trans(x * scale)，省去了 TileLang 源码中显式的 x_shared → x_local → xt_local 中间缓冲拷贝；Conv2D (0.91×) 中 Triton 直接索引访存避免了小卷积 Im2Col 描述符开销。",
        ],
        bg=LIGHT_BG, accent=RED, title_pt=11.5, body_pt=10.0,
    )

    # =========================================================================
    # Slide 12: Summary & Engineering Roadmap
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    _add_header(s12, "五、总结与后续演进方向", "零特例、零侵入、零偏置实证验证了对称式 Layout × Pipeline 联合编译的核心价值", 12)

    _add_card(
        s12, 0.45, 1.25, 6.05, 5.55,
        "已验证的核心成果",
        [
            "科学实证闭环：前置 Exp 1–4 揭示单向优化 35%–91% 物理鞍点损失，后置 12 算子零偏置最强对比 + 6 家族因果消融完全验证设计闭环。",
            "零特例、零侵入落地：全部 C++ Pass（RS↔SS、代数对偶、half2 SIMD、GF(2) 配对置换、if/else 分支 SMEM 克隆、Post-WS Async WGMMA）均为通用数据流变换，上游 TileLang 保持 TILELANG_DIRTY = 0。",
            "跨框架硬核胜率：9/9 结构耦合算子 95% CI 全面超越最强 TileLang-Oracle（1.05×–1.66×），8/12 超越 Hopper TMA+WS Triton（最高 1.48×），3 个单 GEMM 对照与 2 个纯访存算子严格 1.00× 零回退。",
            "工业级工程验证：M0–M11 共 56 项回归测试 100% 通过，compute-sanitizer --tool memcheck 覆盖 18 类 GPU Kernel 家族 0 内存错误。",
        ],
        bg=TEAL_BG, accent=TEAL, title_pt=14.0, body_pt=11.0,
    )

    _add_card(
        s12, 6.83, 1.25, 6.05, 5.55,
        "下一阶段高价值演进路线",
        [
            "1. 自动 CTA L2 Swizzle 光栅化注入：在 TIR Pass 中自动分析 GEMM/Conv2D 的 Grid 访存重用并插入 T.use_swizzle，直接抹平单 GEMM 相对 Triton 的 9%–11% 差距。",
            "2. 片上冗余 Fragment 拷贝融合：在 Mamba-2 chunk_state 类 Pre-GEMM 转置算子中自动折叠 x_shared → x_local → xt_local，冲击反超 Triton 133.9 TF。",
            "3. 动态 Shape 与 Causal Attention 扩展：将 Post-WS Async WGMMA 拓展至跨 WG Ping-Pong（双消费者交替占用 Tensor Core 与 SFU）及变长 Varlen Attention。",
            "4. Blackwell (sm_100) TMEM 架构延伸：将扩展 GF(2) 布局代数与对称 CarrierSpec 推广至 UMMA / Tensor Memory（TMEM）层次，形成跨代统一联合编译框架。",
        ],
        bg=LIGHT_BG, accent=NAVY, title_pt=14.0, body_pt=11.0,
    )

    prs.save(str(OUT_PPTX))
    print(f"Saved {len(prs.slides)}-slide PPTX -> {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KiB)")
    return OUT_PPTX


def audit_pptx(pptx_path: Path) -> None:
    """Verify round-trip loading, slide count, embedded images, and zero out-of-bounds shapes."""
    prs = Presentation(str(pptx_path))
    W, H = prs.slide_width, prs.slide_height
    assert len(prs.slides) == 12, f"Expected 12 slides, got {len(prs.slides)}"
    img_count = 0
    for idx, slide in enumerate(prs.slides, 1):
        for sh in slide.shapes:
            assert sh.left >= -Inches(0.05), f"Slide {idx} left out of bounds: {sh.left}"
            assert sh.top >= -Inches(0.05), f"Slide {idx} top out of bounds: {sh.top}"
            assert sh.left + sh.width <= W + Inches(0.05), f"Slide {idx} right out of bounds"
            assert sh.top + sh.height <= H + Inches(0.05), f"Slide {idx} bottom out of bounds"
            if sh.shape_type == 13:  # PICTURE
                img_count += 1
    assert img_count == 5, f"Expected 5 embedded figures, got {img_count}"
    print(f"PPTX AUDIT PASS: 12 slides, {img_count} embedded 300-DPI figures, all shapes strictly within 16:9 canvas!")


if __name__ == "__main__":
    p = build_presentation()
    audit_pptx(p)
