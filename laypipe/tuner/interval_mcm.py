"""Stage 1: 6-Regime Interval Max-Plus (MCR) conservative epsilon-Pareto pruner."""

from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass
from typing import Sequence

import tvm_ffi

from laypipe._ffi import load_core
from laypipe.ir import CarrierSpec, FlowNode, JointPlan, TileFlowGraph
from laypipe.schedule import GpuHardwareSpec, VerificationReport, VerifiedPlan, get_hardware_spec


@dataclass(frozen=True, slots=True)
class HardwareRegime:
    """One hardware latency anchor theta^(m) for multi-regime Max-Plus evaluation."""

    name: str
    tma_base_cyc: float
    hbm_bytes_per_cyc: float
    simt_issue_cyc: float
    wgmma_cyc: float
    bar_cyc: float
    alu_cyc: float
    occ_1cta_penalty: float = 1.38


# 6-Regime Anchor Grid: {L2-Hot, HBM-Stream, HBM-Congested} x {TensorCore-Bound, VALU/SFU-Bound}
SIX_HARDWARE_REGIMES: tuple[HardwareRegime, ...] = (
    HardwareRegime(
        name="l2_hot_tc",
        tma_base_cyc=260.0,
        hbm_bytes_per_cyc=256.0,
        simt_issue_cyc=12.0,
        wgmma_cyc=220.0,
        bar_cyc=24.0,
        alu_cyc=4.0,
    ),
    HardwareRegime(
        name="l2_hot_valu",
        tma_base_cyc=260.0,
        hbm_bytes_per_cyc=256.0,
        simt_issue_cyc=12.0,
        wgmma_cyc=140.0,
        bar_cyc=24.0,
        alu_cyc=14.0,
    ),
    HardwareRegime(
        name="hbm_stream_tc",
        tma_base_cyc=650.0,
        hbm_bytes_per_cyc=48.0,
        simt_issue_cyc=20.0,
        wgmma_cyc=220.0,
        bar_cyc=24.0,
        alu_cyc=4.0,
    ),
    HardwareRegime(
        name="hbm_stream_valu",
        tma_base_cyc=650.0,
        hbm_bytes_per_cyc=48.0,
        simt_issue_cyc=20.0,
        wgmma_cyc=140.0,
        bar_cyc=24.0,
        alu_cyc=14.0,
    ),
    HardwareRegime(
        name="hbm_congested_tc",
        tma_base_cyc=1350.0,
        hbm_bytes_per_cyc=24.0,
        simt_issue_cyc=30.0,
        wgmma_cyc=220.0,
        bar_cyc=24.0,
        alu_cyc=4.0,
    ),
    HardwareRegime(
        name="hbm_congested_valu",
        tma_base_cyc=1350.0,
        hbm_bytes_per_cyc=24.0,
        simt_issue_cyc=30.0,
        wgmma_cyc=140.0,
        bar_cyc=24.0,
        alu_cyc=14.0,
    ),
)

# Ampere A100 (sm_80) 6-Regime Anchor Grid: cp.async + mma.sync + HBM2e (1.94 TB/s, 108 SMs)
AMPERE_SIX_HARDWARE_REGIMES: tuple[HardwareRegime, ...] = (
    HardwareRegime(
        name="l2_hot_tc",
        tma_base_cyc=220.0,
        hbm_bytes_per_cyc=192.0,
        simt_issue_cyc=14.0,
        wgmma_cyc=260.0,
        bar_cyc=28.0,
        alu_cyc=4.5,
    ),
    HardwareRegime(
        name="l2_hot_valu",
        tma_base_cyc=220.0,
        hbm_bytes_per_cyc=192.0,
        simt_issue_cyc=14.0,
        wgmma_cyc=165.0,
        bar_cyc=28.0,
        alu_cyc=15.0,
    ),
    HardwareRegime(
        name="hbm_stream_tc",
        tma_base_cyc=620.0,
        hbm_bytes_per_cyc=36.0,
        simt_issue_cyc=22.0,
        wgmma_cyc=260.0,
        bar_cyc=28.0,
        alu_cyc=4.5,
    ),
    HardwareRegime(
        name="hbm_stream_valu",
        tma_base_cyc=620.0,
        hbm_bytes_per_cyc=36.0,
        simt_issue_cyc=22.0,
        wgmma_cyc=165.0,
        bar_cyc=28.0,
        alu_cyc=15.0,
    ),
    HardwareRegime(
        name="hbm_congested_tc",
        tma_base_cyc=1300.0,
        hbm_bytes_per_cyc=18.0,
        simt_issue_cyc=32.0,
        wgmma_cyc=260.0,
        bar_cyc=28.0,
        alu_cyc=4.5,
    ),
    HardwareRegime(
        name="hbm_congested_valu",
        tma_base_cyc=1300.0,
        hbm_bytes_per_cyc=18.0,
        simt_issue_cyc=32.0,
        wgmma_cyc=165.0,
        bar_cyc=28.0,
        alu_cyc=15.0,
    ),
)


def get_hardware_regimes(arch: str = "auto") -> tuple[HardwareRegime, ...]:
    """Return architecture-specific 6-regime Max-Plus latency anchors (Hopper vs Ampere)."""
    hw = get_hardware_spec(arch)
    if not hw.supports_wgmma:
        return AMPERE_SIX_HARDWARE_REGIMES
    return SIX_HARDWARE_REGIMES


@dataclass(frozen=True, slots=True)
class ScoredCandidate:
    """A verified JointPlan annotated with its 6-regime Max-Plus cycle vector."""

    plan: JointPlan
    report: VerificationReport
    regime_cycles: tuple[float, ...]
    raw_ii_cycles: tuple[float, ...]
    tma_sensitivity: float
    is_pareto: bool
    kept_as_bucket_seed: bool = False


@dataclass(frozen=True, slots=True)
class PrunedCandidatePool:
    """Output of Stage 1 conservative 6-regime epsilon-Pareto pruning."""

    graph_name: str
    regimes: tuple[HardwareRegime, ...]
    total_input: int
    pareto_count: int
    kept_candidates: tuple[ScoredCandidate, ...]
    pruned_count: int
    elapsed_ms: float


def _get_fn(name: str):
    load_core()
    fn = tvm_ffi.get_global_func(name)
    if fn is None:
        raise RuntimeError(f"Missing C++ pruning FFI function: {name}")
    return fn


def compute_max_cycle_ratio_cpp(
    num_nodes: int,
    src: Sequence[int],
    dst: Sequence[int],
    weights: Sequence[float],
    dists: Sequence[int],
) -> float:
    """Direct wrapper around C++ MaxPlusPruner::ComputeMaxCycleRatio."""
    fn = _get_fn("laypipe.pruning.max_cycle_ratio")
    return float(
        fn(
            int(num_nodes),
            [int(x) for x in src],
            [int(x) for x in dst],
            [float(w) for w in weights],
            [int(k) for k in dists],
        )
    )


def _edge_s2r_and_sync_cost(cs: CarrierSpec, tile_bytes: int, regime: HardwareRegime) -> float:
    """Compute consumer-side S2R / unpack / sync-toll cycles from CopyAbsorptionReport."""
    cost = 0.0
    if cs.storage_scope == "shared.dyn":
        # Baseline SMEM read (LDS/LDSM) + async_wait/mbarrier overhead vs zero-SMEM RegDirect.
        lds_read_cyc = max(8.0, tile_bytes / 256.0)
        if cs.sync_protocol in ("merged_ring_mbarrier", "tma_mbarrier", "cp_async_ring"):
            cost += 0.75 * regime.bar_cyc + lds_read_cyc
        elif cs.stop_point == "stop0_cvt":
            cost += 2.0 * regime.bar_cyc + lds_read_cyc + 24.0
        elif cs.carrier_kind == "ScratchSMEM" and cs.stop_point == "stop1a_s2r":
            cost += regime.bar_cyc + lds_read_cyc + 20.0
        else:
            cost += 1.25 * regime.bar_cyc + lds_read_cyc

    if cs.absorption is not None and cs.absorption.path_kind == "S2R":
        bc = max(1, cs.absorption.bank_conflict_way)
        cost += 10.0 * (bc - 1)
        cost += cs.absorption.subbyte_unpack_ops * regime.alu_cyc
        cost += 0.5 * cs.absorption.downgrade_cost_cyc
    return cost


def _load_latency_and_issue(
    fg: TileFlowGraph,
    node: FlowNode,
    plan: JointPlan,
    regime: HardwareRegime,
) -> tuple[float, float]:
    """Return (raw_completion_latency_cyc, producer_issue_throughput_cyc) for a load node."""
    out_edges = fg.out_edges(node.op_id)
    if not out_edges:
        return 0.0, 0.0

    # Loop-invariant load (e.g. Q in FA3) is amortized outside the inner loop
    if not node.in_loop and all(not e.in_loop for e in out_edges):
        return 1.0, 1.0

    total_bytes = sum(max(0, e.tile_bytes) for e in out_edges)
    primary_cs = plan.carriers.get(out_edges[0].edge_id)
    if primary_cs is None:
        return regime.tma_base_cyc * 0.5, 16.0

    rep = primary_cs.absorption
    is_async_ring = (
        primary_cs.storage_scope == "shared.dyn"
        and primary_cs.sync_protocol in ("merged_ring_mbarrier", "tma_mbarrier", "cp_async_ring")
        and primary_cs.version_count >= 2
    )

    if is_async_ring:
        splits = max(1, rep.tma_splits) if (rep is not None and rep.can_tma) else 1
        issue_cyc = 8.0 * splits + total_bytes / (regime.hbm_bytes_per_cyc * 2.5)
        complete_cyc = (
            regime.tma_base_cyc
            + total_bytes / regime.hbm_bytes_per_cyc
            + 8.0 * splits
        )
        if primary_cs.carrier_kind == "DecoupledFanOut":
            # Small secondary-slot shuffle overhead, vastly outweighed by restored async pipelining
            issue_cyc += 6.0
            complete_cyc += 12.0
        return complete_cyc, issue_cyc

    if primary_cs.storage_scope == "local.fragment":
        # Direct G2R SIMT load (e.g. Stop 1b, MoE scale packed/direct, Exp 1B lightweight)
        if rep is not None:
            sectors = max(1, rep.gmem_sectors_32b)
            v_max = max(1, rep.max_vec_bytes)
            vec_factor = min(4.0, 16.0 / float(v_max))
            extra_subbyte = 24.0 * regime.alu_cyc if rep.breaks_subbyte else 0.0
        else:
            sectors = max(1, (total_bytes + 1023) // 1024)
            vec_factor = 1.0
            extra_subbyte = 0.0
        # Lightweight L2-resident small tiles (e.g. <= 4 KiB) pay lower latency than large HBM tiles
        base_lat = regime.tma_base_cyc * (0.20 if total_bytes <= 4096 else 0.55)
        coalesced_issue = sectors * (4.0 if vec_factor <= 1.0 else regime.simt_issue_cyc * vec_factor)
        simt_lat = (
            base_lat
            + coalesced_issue
            + total_bytes / regime.hbm_bytes_per_cyc
            + extra_subbyte
        )
        # Coalesced LDG.128 is scoreboard-pipelined; uncoalesced LDG stalls warp issue directly.
        issue_cyc = coalesced_issue + total_bytes / (regime.hbm_bytes_per_cyc * 1.5) + extra_subbyte
        return simt_lat, issue_cyc

    # Single-stage SMEM load (d=1 or undecoupled fanout with async blocked)
    sync_lat = (
        regime.tma_base_cyc * 0.85
        + total_bytes / regime.hbm_bytes_per_cyc
        + regime.bar_cyc
    )
    return sync_lat, sync_lat * 0.55


def _compute_node_costs(
    fg: TileFlowGraph,
    node: FlowNode,
    plan: JointPlan,
    regime: HardwareRegime,
) -> tuple[float, float]:
    """Return (exec_latency_cyc, s2r_preamble_cyc) for a non-load node."""
    in_edges = fg.in_edges(node.op_id)
    s2r_cost = 0.0
    for e in in_edges:
        cs = plan.carriers.get(e.edge_id)
        if cs is not None:
            s2r_cost += _edge_s2r_and_sync_cost(cs, e.tile_bytes, regime)

    kind = node.op_kind
    if kind in ("wgmma", "mma"):
        base = regime.wgmma_cyc
    elif kind == "lop3_dequant":
        base = 16.0 * regime.alu_cyc
    elif kind == "reduce":
        base = 10.0 * regime.alu_cyc
    elif kind in ("elem", "cast"):
        base = 6.0 * regime.alu_cyc
    elif kind in ("reshape", "broadcast"):
        base = 1.5 * regime.alu_cyc
    elif kind == "store":
        # Loop-invariant epilogue store amortized outside inner loop
        base = 1.0 if not node.in_loop else (12.0 + regime.simt_issue_cyc)
    else:
        base = 4.0 * regime.alu_cyc

    return base + s2r_cost, s2r_cost


def compute_mio_and_short_sb_cost(
    fg: TileFlowGraph,
    plan: JointPlan,
    report: VerificationReport,
    regime: HardwareRegime,
    hw: GpuHardwareSpec | None = None,
) -> tuple[float, float]:
    """E2/E3 calibrated unified MIO queue load & short_scoreboard dependency chain cost.

    On NVIDIA Hopper/Ampere SMs, `LDGSTS` (`cp.async`), `LDS/STS`, and `SHFL` contend on the
    SAME MIO instruction queue:
      T_MIO = T_LDGSTS + T_LDS_STS + T_SHFL
    Meanwhile, Hopper `WGMMA-SS` consumes SMEM directly without SIMT `LDS`, leaving MIO headroom.
    Additionally, when active warps/SM are low (e.g. `num_warps <= 4` and `cta/SM <= 2`),
    back-to-back `SHFL` butterfly chains stall on `short_scoreboard`.
    """
    supports_wgmma = (
        bool(hw.supports_wgmma)
        if hw is not None
        else (regime not in AMPERE_SIX_HARDWARE_REGIMES)
    )
    has_wgmma = supports_wgmma and any(n.op_kind == "wgmma" for n in fg.nodes.values())
    t_ldgsts = 0.0
    t_lds_sts = 0.0
    t_shfl = 0.0
    total_shfl_rounds = 0

    for eid, cs in plan.carriers.items():
        edge = fg.edges.get(eid)
        if edge is None or not edge.in_loop:
            continue
        dst_node = fg.nodes.get(edge.dst_op)
        tbytes = max(0, edge.tile_bytes)
        if cs.storage_scope == "shared.dyn":
            # TMA runs asynchronously off the MIO queue; cp.async (LDGSTS) consumes MIO slots
            uses_tma = bool(
                cs.absorption is not None
                and cs.absorption.can_tma
                and cs.sync_protocol in ("merged_ring_mbarrier", "tma_mbarrier")
            )
            if not uses_tma and cs.version_count >= 2:
                t_ldgsts += max(6.0, tbytes / 512.0)
            # WGMMA directly consumes SMEM operand without SIMT LDS; non-WGMMA consumers issue LDS
            if not (has_wgmma and dst_node is not None and dst_node.op_kind == "wgmma"):
                t_lds_sts += max(8.0, tbytes / 256.0)
            if cs.stop_point == "stop0_cvt":
                t_lds_sts += max(12.0, tbytes / 256.0)
        if cs.shfl_rounds > 0:
            total_shfl_rounds += cs.shfl_rounds
            # Each butterfly round issues 1 SHFL per active register word across the warp
            t_shfl += 16.0 * float(cs.shfl_rounds) * (1.0 if has_wgmma else 1.45)

    t_mio = t_ldgsts + t_lds_sts + t_shfl
    # E3 mb_d3 law: low active warps expose short_scoreboard latency on serial SHFL chains
    active_warps_sm = max(1, plan.num_warps * max(1, report.est_cta_per_sm))
    low_warp_mult = 1.6 if active_warps_sm <= 8 else (1.15 if active_warps_sm <= 16 else 0.75)
    t_short_sb = 22.0 * float(total_shfl_rounds) * low_warp_mult
    return t_mio, t_short_sb


def compute_wave_quantization_factor(
    tile_shape: tuple[int, ...],
    problem_shape: tuple[int, ...] | None,
    est_cta_per_sm: int,
    num_sms: int = 114,
) -> tuple[float, float]:
    """Compute GPU-wide (wave_waste_mult, sm_throughput_norm) from E5 Multi-CTA Wave Law.

    Returns:
      - `wave_waste`: >= 1.0 tail-wave idle SM multiplier;
      - `gpu_norm`: factor multiplying single-CTA II to yield GPU-wide relative time
                    `II_cta / (tile_area * eff_ctas) * wave_waste`.
    """
    if (
        problem_shape is None
        or len(problem_shape) < 2
        or len(tile_shape) < 2
        or tile_shape[0] <= 0
        or tile_shape[1] <= 0
    ):
        return 1.0, 1.0
    m_dim, n_dim = int(problem_shape[0]), int(problem_shape[1])
    bm, bn = int(tile_shape[0]), int(tile_shape[1])
    grid_ctas = max(1, math.ceil(m_dim / bm) * math.ceil(n_dim / bn))
    ctas = max(1, int(est_cta_per_sm))
    eff_ctas = min(float(ctas), 4.0)
    sms = max(1, int(num_sms))
    sm_wave_slots = sms * max(1, min(ctas, 2))
    wave_waste = (math.ceil(grid_ctas / sm_wave_slots) * sm_wave_slots) / float(grid_ctas)
    sm_tail = (math.ceil(grid_ctas / sms) * sms) / float(grid_ctas)
    wave_mult = 0.5 * wave_waste + 0.5 * sm_tail
    tile_area = float(bm * bn)
    # Normalized around canonical 128x128 single-CTA reference tile (16384 elems)
    gpu_norm = (16384.0 / (tile_area * eff_ctas)) * wave_mult
    return wave_mult, gpu_norm


def evaluate_plan_regimes(
    fg: TileFlowGraph,
    plan: JointPlan,
    report: VerificationReport,
    regimes: Sequence[HardwareRegime] = SIX_HARDWARE_REGIMES,
    *,
    problem_shape: tuple[int, ...] | None = None,
    hw: GpuHardwareSpec | None = None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Evaluate exact Max-Plus II and occupancy-adjusted cycle cost across all regimes.

    Uses a single batched C++17 FFI call (`laypipe.pruning.batch_max_cycle_ratio`)
    over the constructed periodic dependency graph G_sched(x).
    """
    op_ids = sorted(fg.nodes.keys())
    id_to_idx = {op_id: i for i, op_id in enumerate(op_ids)}
    # Add 1 extra virtual node representing CTA/WG serialization bottleneck floor
    num_nodes = len(op_ids) + 1
    floor_idx = len(op_ids)

    # Build topology edges once (identical across regimes); compute per-regime weights
    edge_src: list[int] = []
    edge_dst: list[int] = []
    edge_dist: list[int] = []
    edge_roles: list[tuple[str, int, int]] = []  # (kind, op_id_or_eid, extra)

    # 1. Per-node self-throughput loops (iter_dist = 1)
    for op_id in op_ids:
        u = id_to_idx[op_id]
        edge_src.append(u)
        edge_dst.append(u)
        edge_dist.append(1)
        edge_roles.append(("self", op_id, 0))

    # Identify primary ring depth for any DecoupledFanOut load node so secondary consumers
    # inherit the primary ring's WAR back-pressure distance instead of serializing at k=1.
    fanout_ring_depth: dict[int, int] = {}
    for eid, e in fg.edges.items():
        cs = plan.carriers.get(eid)
        if cs is not None and cs.carrier_kind == "DecoupledFanOut" and cs.version_count >= 2:
            prev = fanout_ring_depth.get(e.src_op, 1)
            fanout_ring_depth[e.src_op] = max(prev, cs.version_count)

    # 2. Dataflow RAW (iter_dist = 0) & Back-pressure WAR (iter_dist = version_count)
    for eid, e in sorted(fg.edges.items()):
        if not e.in_loop:
            continue
        u = id_to_idx[e.src_op]
        v = id_to_idx[e.dst_op]
        cs = plan.carriers.get(eid)
        # RAW edge: src -> dst (iter_dist = 0)
        edge_src.append(u)
        edge_dst.append(v)
        edge_dist.append(0)
        edge_roles.append(("raw", eid, e.src_op))

        # WAR back-pressure edge: dst -> src (iter_dist = version_count >= 1)
        ver = max(1, cs.version_count) if cs is not None else 1
        if e.src_op in fanout_ring_depth:
            ver = max(ver, fanout_ring_depth[e.src_op])
        edge_src.append(v)
        edge_dst.append(u)
        edge_dist.append(ver)
        edge_roles.append(("war", eid, e.dst_op))

    # 3. Single-WG / WarpGroup throughput floor self-loop (iter_dist = 1)
    edge_src.append(floor_idx)
    edge_dst.append(floor_idx)
    edge_dist.append(1)
    edge_roles.append(("wg_floor", -1, 0))

    # Populate weights across all regimes in one flat array
    num_regimes = len(regimes)
    weights_flat: list[float] = []
    is_ws = plan.topology.startswith("ws_")

    for regime in regimes:
        load_comp: dict[int, float] = {}
        load_issue: dict[int, float] = {}
        comp_exec: dict[int, float] = {}
        comp_s2r: dict[int, float] = {}
        wg_work: dict[int, float] = {}

        for op_id in op_ids:
            node = fg.nodes[op_id]
            ns = plan.node_states.get(op_id)
            wg_id = ns.warpgroup_id if ns is not None else 0
            if node.op_kind == "load":
                c_lat, i_lat = _load_latency_and_issue(fg, node, plan, regime)
                load_comp[op_id] = c_lat
                load_issue[op_id] = i_lat
                wg_work[wg_id] = wg_work.get(wg_id, 0.0) + i_lat
            else:
                e_lat, s_lat = _compute_node_costs(fg, node, plan, regime)
                comp_exec[op_id] = e_lat
                comp_s2r[op_id] = s_lat
                wg_work[wg_id] = wg_work.get(wg_id, 0.0) + e_lat

        # Multi-consumer WS (ws_2cons / ws_3cons) scales effective consumer throughput
        if is_ws and plan.num_warps >= 12:
            cons_wgs = max(1, (plan.num_warps - 4) // 4)
            if 1 in wg_work:
                wg_work[1] = wg_work[1] / (1.0 + 0.65 * (cons_wgs - 1))

        wg_floor_cyc = max(wg_work.values()) if wg_work else 0.0

        for role, ident, aux in edge_roles:
            if role == "self":
                node = fg.nodes[ident]
                if node.op_kind == "load":
                    weights_flat.append(load_issue[ident])
                else:
                    weights_flat.append(comp_exec[ident])
            elif role == "raw":
                src_node = fg.nodes[aux]
                if src_node.op_kind == "load":
                    weights_flat.append(load_comp[aux])
                else:
                    weights_flat.append(comp_exec[aux])
            elif role == "war":
                cs = plan.carriers.get(ident)
                dst_node = fg.nodes[aux]
                if dst_node.op_kind == "load":
                    weights_flat.append(load_issue[aux])
                elif cs is not None and cs.sync_protocol == "early_rs_release":
                    # Principle 4: Early RS release frees SMEM slot right after S2R load!
                    weights_flat.append(max(12.0, comp_s2r[aux]))
                else:
                    weights_flat.append(comp_exec[aux])
            else:  # wg_floor
                weights_flat.append(wg_floor_cyc)

    batch_fn = _get_fn("laypipe.pruning.batch_max_cycle_ratio")
    raw_ii = [
        float(v)
        for v in batch_fn(
            num_nodes,
            edge_src,
            edge_dst,
            weights_flat,
            edge_dist,
            num_regimes,
        )
    ]

    # Occupancy, MIO contention, short_scoreboard, spill, and GPU Wave Quantization multipliers
    adjusted: list[float] = []
    spill_mult = 1.35 if (report.spill_risk and not report.reg_near_cliff) else (
        1.10 if report.spill_risk else 1.0
    )
    num_sms = hw.num_sms if hw is not None else 114
    wave_mult, gpu_norm = compute_wave_quantization_factor(
        plan.tile_shape, problem_shape, report.est_cta_per_sm, num_sms=num_sms
    )
    has_wave_model = problem_shape is not None and len(problem_shape) >= 2 and len(plan.tile_shape) >= 2
    for ii, regime in zip(raw_ii, regimes):
        t_mio, t_short_sb = compute_mio_and_short_sb_cost(fg, plan, report, regime, hw=hw)
        # Stage 3a unified max(·): HBM/TC/WG critical path vs MIO queue vs short_scoreboard!
        ii_phys = max(ii, t_mio, t_short_sb)
        if has_wave_model:
            # Multi-CTA SM-normalized GPU time with exact wave quantization
            adjusted.append(ii_phys * gpu_norm * spill_mult)
        else:
            occ_mult = 1.0 if report.est_cta_per_sm >= 2 else regime.occ_1cta_penalty
            adjusted.append(ii_phys * occ_mult * spill_mult)

    return tuple(adjusted), tuple(raw_ii)


class IntervalMaxPlusPruner:
    """Stage 1/3a conservative 6-regime epsilon-Pareto pruner backed by C++17."""

    def __init__(
        self,
        regimes: Sequence[HardwareRegime] | None = None,
        eps: float = 0.08,
        arch: str | None = None,
        problem_shape: tuple[int, ...] | None = None,
        hw: GpuHardwareSpec | None = None,
    ) -> None:
        self.hw = hw if hw is not None else (get_hardware_spec(arch) if arch is not None else None)
        if regimes is not None:
            self.regimes = tuple(regimes)
        elif arch is not None:
            self.regimes = get_hardware_regimes(arch)
        elif self.hw is not None:
            self.regimes = get_hardware_regimes(self.hw.arch)
        else:
            self.regimes = SIX_HARDWARE_REGIMES
        self.eps = float(eps)
        self.problem_shape = problem_shape

    def prune(
        self,
        fg: TileFlowGraph,
        verified_plans: Sequence[VerifiedPlan],
        *,
        keep_bucket_seeds: bool = True,
    ) -> PrunedCandidatePool:
        t0 = time.perf_counter()
        legal = [vp for vp in verified_plans if vp.report.is_legal]
        if not legal:
            return PrunedCandidatePool(
                graph_name=fg.name,
                regimes=self.regimes,
                total_input=0,
                pareto_count=0,
                kept_candidates=(),
                pruned_count=0,
                elapsed_ms=0.0,
            )

        num_cands = len(legal)
        num_regimes = len(self.regimes)
        costs_flat: list[float] = []
        raw_iis: list[tuple[float, ...]] = []
        adj_costs: list[tuple[float, ...]] = []
        safety_tiers: list[int] = []
        spill_flags: list[int] = []

        for vp in legal:
            adj, raw = evaluate_plan_regimes(
                fg,
                vp.plan,
                vp.report,
                self.regimes,
                problem_shape=self.problem_shape,
                hw=self.hw,
            )
            adj_costs.append(adj)
            raw_iis.append(raw)
            costs_flat.extend(adj)
            # Treat reg_near_cliff (+/-16r margin) conservatively so ptxas gets final say
            eff_tier = max(2, int(vp.report.est_cta_per_sm)) if vp.report.reg_near_cliff else int(vp.report.est_cta_per_sm)
            safety_tiers.append(eff_tier)
            spill_flags.append(0 if vp.report.reg_near_cliff else (1 if vp.report.spill_risk else 0))

        prune_fn = _get_fn("laypipe.pruning.epsilon_pareto_prune")
        pareto_idx_set = {
            int(idx)
            for idx in prune_fn(
                costs_flat,
                num_cands,
                num_regimes,
                safety_tiers,
                spill_flags,
                self.eps,
            )
        }

        # Optional bucket-seed preservation so BO initial batch spans all structural modes
        seed_idx_set: set[int] = set()
        if keep_bucket_seeds:
            buckets: dict[tuple, list[int]] = {}
            for i, vp in enumerate(legal):
                stop_sig = tuple(
                    (eid, vp.plan.carriers[eid].stop_point, vp.plan.carriers[eid].storage_scope)
                    for eid in sorted(vp.plan.carriers)
                )
                bkey = (stop_sig, vp.plan.pipeline_stages, vp.plan.topology)
                buckets.setdefault(bkey, []).append(i)
            for indices in buckets.values():
                best_i = min(indices, key=lambda idx: sum(adj_costs[idx]) / num_regimes)
                if best_i not in pareto_idx_set:
                    seed_idx_set.add(best_i)

        kept_indices = sorted(pareto_idx_set | seed_idx_set)
        kept_candidates: list[ScoredCandidate] = []
        for idx in kept_indices:
            vp = legal[idx]
            adj = adj_costs[idx]
            raw = raw_iis[idx]
            # TMA sensitivity: ratio between HBM-Congested and L2-Hot (first vs last regime)
            sens = adj[-1] / max(1e-6, adj[0])
            updated_plan = dataclasses.replace(vp.plan, predicted_regime_cycles=adj)
            kept_candidates.append(
                ScoredCandidate(
                    plan=updated_plan,
                    report=vp.report,
                    regime_cycles=adj,
                    raw_ii_cycles=raw,
                    tma_sensitivity=sens,
                    is_pareto=(idx in pareto_idx_set),
                    kept_as_bucket_seed=(idx in seed_idx_set),
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PrunedCandidatePool(
            graph_name=fg.name,
            regimes=self.regimes,
            total_input=num_cands,
            pareto_count=len(pareto_idx_set),
            kept_candidates=tuple(kept_candidates),
            pruned_count=num_cands - len(kept_candidates),
            elapsed_ms=elapsed_ms,
        )
