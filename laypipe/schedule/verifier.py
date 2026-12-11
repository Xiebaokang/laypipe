"""Unified physical & semantic verifier for LayPipe JointPlans (Hopper sm_90a & Ampere sm_80)."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

from laypipe.ir import CarrierSpec, JointPlan, TileFlowGraph


@dataclass(frozen=True, slots=True)
class HopperHardwareSpec:
    """Physical SM resource ceilings, cliffs, and ISA capabilities for NVIDIA GPUs."""

    arch: str = "sm_90a"
    c_smem_bytes: int = 232_448  # 227 KiB dynamic SMEM ceiling on H100
    smem_2cta_cliff_bytes: int = 116_224  # 113.5 KiB 2-CTA/SM half-capacity cliff
    rf_per_sm: int = 65_536  # 64K 32-bit registers per SM
    max_regs_per_thread: int = 255
    reg_granularity: int = 8  # Register allocation / setmaxnreg step
    max_warps_per_sm: int = 64
    threads_per_warp: int = 32
    threads_per_wg: int = 128  # 4 warps per Hopper WarpGroup
    smem_align_bytes: int = 128
    # Architectural ISA capabilities (Hopper sm_90a defaults)
    num_sms: int = 114  # H100 PCIe = 114 SMs (H100 SXM = 132, auto-detected when arch="auto")
    supports_tma: bool = True
    supports_wgmma: bool = True
    # Exact Tensor Core PTX ISA operand memory tiers:
    # - Hopper sm_90a (`wgmma.mma_async`): A in {Reg, SMEM}, B strictly SMEM-pinned, C/D in Reg (SS/RS only).
    # - Ampere sm_80 / Ada sm_89 (`mma.sync.aligned`): A in Reg, B in Reg, C/D in Reg (100% RR at ISA level;
    #   TileLang/CUTLASS DSL `T.gemm(A_shared, B_frag, C)` lowers to `ldmatrix(A_shared->Reg) + mma.sync(RR)`).
    mma_isa_kind: str = "wgmma"
    mma_isa_a_tiers: tuple[str, ...] = ("reg", "smem")
    mma_isa_b_tiers: tuple[str, ...] = ("smem",)
    mma_isa_c_tier: str = "reg"
    dsl_gemm_allows_reg_rhs: bool = False  # Hopper WGMMA forbids Reg-RHS; Ampere mma.sync(RR) allows it natively
    supports_mma_sr: bool = False  # Backward-compatible alias for dsl_gemm_allows_reg_rhs (DSL T.gemm(S,R) -> ldmatrix+mma.sync)
    supports_ldsm_trans: bool = True  # ldmatrix.sync.aligned.m8n8.x4.trans (Ampere+ / Hopper)
    supports_warp_specialization: bool = True
    supports_setmaxnreg: bool = True
    supports_fp8_tensorcore: bool = True
    max_shfl_rounds_mma_lds: int = 1  # E3 MIO law: mma.sync + high-LDS MIO-saturated budget
    max_shfl_rounds_wgmma_ss: int = 3  # E2/E3 law: WGMMA-SS (0-LDS) / Epilogue MIO-free budget
    reg_soft_margin: int = 16  # G3 law: +/-16 regs soft safety margin before ptxas verification
    default_ring_slot_policy: str = "full_stages"


GpuHardwareSpec = HopperHardwareSpec

DEFAULT_HOPPER_SPEC = HopperHardwareSpec()
DEFAULT_AMPERE_SPEC = HopperHardwareSpec(
    arch="sm_80",
    c_smem_bytes=166_912,          # 163 KiB max dynamic SMEM per SM on A100
    smem_2cta_cliff_bytes=83_456,  # 81.5 KiB half-capacity 2-CTA/SM cliff on A100
    rf_per_sm=65_536,
    max_regs_per_thread=255,
    reg_granularity=8,
    max_warps_per_sm=64,
    threads_per_warp=32,
    threads_per_wg=128,
    smem_align_bytes=128,
    num_sms=108,                   # A100 SXM/PCIe = 108 SMs
    supports_tma=False,
    supports_wgmma=False,
    mma_isa_kind="mma_sync",
    mma_isa_a_tiers=("reg",),      # PTX ISA sm_80: mma.sync.aligned takes A strictly in Reg
    mma_isa_b_tiers=("reg",),      # PTX ISA sm_80: mma.sync.aligned takes B strictly in Reg
    mma_isa_c_tier="reg",          # PTX ISA sm_80: mma.sync.aligned takes C/D strictly in Reg
    dsl_gemm_allows_reg_rhs=True,  # DSL T.gemm(A_shared, B_frag, C) -> ldmatrix(A) + mma.sync(Reg,Reg,Reg)
    supports_mma_sr=True,
    supports_ldsm_trans=True,
    supports_warp_specialization=False,
    supports_setmaxnreg=False,
    supports_fp8_tensorcore=False,
    max_shfl_rounds_mma_lds=1,
    max_shfl_rounds_wgmma_ss=1,
    reg_soft_margin=16,
    default_ring_slot_policy="cp_async_minus_one",
)


def detect_gpu_num_sms(default: int | None = None) -> int | None:
    """Auto-detect physical SM count on the active CUDA device."""
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.get_device_properties(0).multi_processor_count)
    except Exception:
        pass
    return default


def detect_gpu_arch(default: str = "sm_90a") -> str:
    """Auto-detect the active CUDA device SM architecture (e.g. 'sm_90a' on H100, 'sm_80' on A100)."""
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            if major == 9 and minor == 0:
                return "sm_90a"
            if major >= 9:
                return f"sm_{major}{minor}a"
            return f"sm_{major}{minor}"
    except Exception:
        pass
    return default


def get_hardware_spec(arch: str = "auto") -> HopperHardwareSpec:
    """Return physical SM resource & ISA capability spec for Hopper (`sm_90a`), Ampere (`sm_80`/`sm_86`), or Ada (`sm_89`)."""
    a = arch.lower().strip()
    auto_mode = a in ("", "auto", "cuda")
    if auto_mode:
        a = detect_gpu_arch()
    if a.startswith("sm_80") or "a100" in a or a == "ampere":
        spec = DEFAULT_AMPERE_SPEC
    elif a.startswith("sm_86"):
        spec = dataclasses.replace(
            DEFAULT_AMPERE_SPEC,
            arch="sm_86",
            c_smem_bytes=101_376,          # 99 KiB dynamic SMEM ceiling on sm_86
            smem_2cta_cliff_bytes=50_688,  # 49.5 KiB 2-CTA cliff
            num_sms=84,
        )
    elif a.startswith("sm_89") or "ada" in a or "l40" in a:
        spec = dataclasses.replace(
            DEFAULT_AMPERE_SPEC,
            arch="sm_89",
            c_smem_bytes=101_376,          # 99 KiB dynamic SMEM ceiling on sm_89
            smem_2cta_cliff_bytes=50_688,
            num_sms=142,
            supports_fp8_tensorcore=True,
        )
    else:
        spec = DEFAULT_HOPPER_SPEC
    if auto_mode:
        live_sms = detect_gpu_num_sms()
        if live_sms is not None and live_sms > 0:
            spec = dataclasses.replace(spec, num_sms=live_sms)
    return spec


@dataclass(frozen=True, slots=True)
class VerificationReport:
    """Complete physical ledger & legality verdict for a JointPlan."""

    is_legal: bool
    violations: tuple[str, ...]
    total_smem_bytes: int
    ring_smem_bytes: int
    scratch_smem_bytes: int
    fanout_sec_smem_bytes: int
    smem_margin_cap: int
    smem_margin_2cta: int
    est_regs_per_thread: int
    est_regs_aligned: int
    reg_2cta_cliff: int
    reg_margin_2cta: int
    cta_total_regs: int
    max_cta_by_smem: int
    max_cta_by_reg: int
    max_cta_by_warps: int
    est_cta_per_sm: int
    spill_risk: bool
    deadlock_free: bool
    async_contract_ok: bool
    reg_near_cliff: bool = False


def _align_up(value: int, step: int) -> int:
    if value <= 0:
        return 0
    return ((value + step - 1) // step) * step


def _align_down(value: int, step: int) -> int:
    if value <= 0:
        return 0
    return (value // step) * step


class UnifiedVerifier:
    """Enforces the 4 physical & semantic laws before pruning/codegen."""

    def __init__(self, hw: HopperHardwareSpec = DEFAULT_HOPPER_SPEC) -> None:
        self.hw = hw

    def verify(self, fg: TileFlowGraph, plan: JointPlan) -> VerificationReport:
        hw = self.hw
        violations: list[str] = []

        # ------------------------------------------------------------------
        # Law 1: On-chip SMEM spatiotemporal capacity conservation
        # ------------------------------------------------------------------
        ring_smem = 0
        scratch_smem = max(0, plan.scratch_smem_bytes)
        epilogue_smem = 0
        fanout_sec_smem = 0

        for eid, cs in plan.carriers.items():
            if eid not in fg.edges:
                violations.append(f"Carrier references unknown edge_id={eid}")
                continue
            edge = fg.edges[eid]
            tbytes = max(0, edge.tile_bytes)
            dst_node = fg.nodes.get(edge.dst_op)
            if (
                cs.carrier_kind == "ScratchSMEM"
                and not edge.in_loop
                and dst_node is not None
                and dst_node.op_kind == "store"
            ):
                # Post-loop epilogue staging buffer aliases loop SMEM via MergeSharedMemoryAllocations
                epilogue_smem += tbytes
                continue
            if cs.carrier_kind == "RingSMEM" or (
                cs.carrier_kind == "PrepackHBM" and cs.storage_scope == "shared.dyn"
            ):
                slots = max(1, cs.version_count)
                ring_smem += slots * tbytes
            elif cs.carrier_kind == "ScratchSMEM":
                scratch_smem += tbytes
            elif cs.carrier_kind == "DecoupledFanOut":
                slots = max(1, cs.version_count)
                ring_smem += slots * tbytes
                # Secondary single-slot decoupled consumer buffer
                fanout_sec_smem += tbytes
            elif cs.storage_scope == "shared.dyn":
                slots = max(1, cs.version_count)
                ring_smem += slots * tbytes

        total_smem = max(ring_smem + scratch_smem + fanout_sec_smem, epilogue_smem)
        smem_margin_cap = hw.c_smem_bytes - total_smem
        smem_margin_2cta = hw.smem_2cta_cliff_bytes - total_smem

        if total_smem > hw.c_smem_bytes:
            violations.append(
                f"SMEM capacity wall exceeded: {total_smem} B > {hw.c_smem_bytes} B"
            )

        # ------------------------------------------------------------------
        # Law 2: Register file live-window superposition & occupancy cliff
        # ------------------------------------------------------------------
        num_warps = max(1, plan.num_warps)
        cta_threads = num_warps * hw.threads_per_warp
        if num_warps > hw.max_warps_per_sm:
            violations.append(
                f"CTA warps ({num_warps}) exceeds SM limit ({hw.max_warps_per_sm})"
            )

        # Identify distinct WarpGroups and consumer threads
        wg_ids = sorted({ns.warpgroup_id for ns in plan.node_states.values()}) or [0]
        if plan.topology.startswith("ws_") and not hw.supports_warp_specialization:
            violations.append(
                f"Topology '{plan.topology}' requires Warp Specialization, unsupported on {hw.arch}"
            )
        if plan.post_ws_schedule != "none" and not hw.supports_warp_specialization:
            violations.append(
                f"post_ws_schedule '{plan.post_ws_schedule}' requires Hopper Warp Specialization / "
                f"async WGMMA, unsupported on {hw.arch}"
            )
        is_ws = (
            plan.topology.startswith("ws_")
            and len(wg_ids) >= 2
            and hw.supports_warp_specialization
        )
        if is_ws:
            # Producer WG = 1 WG (4 warps); remaining warps are consumer WGs
            consumer_warps = max(4, num_warps - 4)
        else:
            consumer_warps = num_warps
        consumer_threads = consumer_warps * hw.threads_per_warp

        # Fragment registers from edges kept in registers (deduplicated per producer op)
        frag_regs = 0
        seen_frag_src: set[tuple[int, int]] = set()
        addr_unpack_regs = max(0, plan.extra_addr_regs)
        for eid, cs in plan.carriers.items():
            if eid not in fg.edges:
                continue
            edge = fg.edges[eid]
            if cs.storage_scope == "local.fragment" and edge.tile_bytes > 0:
                if edge.relocatable or cs.carrier_kind == "RegDirect":
                    key = (edge.src_op, edge.tile_bytes)
                    if key not in seen_frag_src:
                        seen_frag_src.add(key)
                        # 4 bytes per 32-bit register distributed across consumer threads
                        per_thread_regs = math.ceil(edge.tile_bytes / (consumer_threads * 4))
                        frag_regs += per_thread_regs
            if cs.absorption is not None:
                # Derive extra addressing / unpack registers directly from CopyAbsorptionReport
                if cs.absorption.path_kind == "G2R" and cs.absorption.gmem_sectors_32b > 2:
                    addr_unpack_regs += min(16, cs.absorption.gmem_sectors_32b)
                if cs.absorption.bank_conflict_way > 1:
                    addr_unpack_regs += min(8, cs.absorption.bank_conflict_way)
                addr_unpack_regs += max(0, cs.absorption.subbyte_unpack_ops // 2)

        # Overlap schedule adds live-window superposition across concurrent tiles
        overlap_regs = 0
        if plan.topology == "overlap":
            overlap_regs = 16

        est_regs_raw = max(1, plan.base_regs_per_thread) + frag_regs + addr_unpack_regs + overlap_regs
        est_regs_aligned = _align_up(est_regs_raw, hw.reg_granularity)

        # Check per-WG setmaxnreg budgets and CTA-wide 65,536 RF conservation
        wg_max_quota: dict[int, int] = {}
        for ns in plan.node_states.values():
            prev = wg_max_quota.get(ns.warpgroup_id, 0)
            if ns.reg_quota > prev:
                wg_max_quota[ns.warpgroup_id] = ns.reg_quota

        if is_ws:
            # Producer WG (id=0) uses its quota (default 40); consumers split remaining WGs
            prod_quota = _align_up(wg_max_quota.get(0, 40), hw.reg_granularity)
            cons_quotas = [
                _align_up(q, hw.reg_granularity)
                for wg_id, q in wg_max_quota.items()
                if wg_id > 0
            ]
            cons_quota = max(cons_quotas) if cons_quotas else _align_up(est_regs_aligned, hw.reg_granularity)
            num_cons_wgs = max(1, (num_warps - 4) // 4)
            cta_total_regs = (
                hw.threads_per_wg * prod_quota
                + num_cons_wgs * hw.threads_per_wg * cons_quota
            )
            effective_cap = min(hw.max_regs_per_thread, cons_quota)
            if prod_quota > hw.max_regs_per_thread or cons_quota > hw.max_regs_per_thread:
                violations.append(
                    f"setmaxnreg quota exceeds hardware max 255 (prod={prod_quota}, cons={cons_quota})"
                )
            if cta_total_regs > hw.rf_per_sm:
                violations.append(
                    f"WS setmaxnreg CTA register sum ({cta_total_regs}) exceeds SM RF ({hw.rf_per_sm})"
                )
        else:
            cons_quota = max(wg_max_quota.values()) if wg_max_quota else hw.max_regs_per_thread
            effective_cap = min(hw.max_regs_per_thread, cons_quota)
            cta_total_regs = cta_threads * est_regs_aligned

        spill_risk = est_regs_raw > effective_cap
        soft_margin = max(0, int(hw.reg_soft_margin))
        if est_regs_raw > hw.max_regs_per_thread + soft_margin:
            violations.append(
                f"Estimated live registers ({est_regs_raw}) exceeds max 255+{soft_margin} regs/thread"
            )
        elif is_ws and est_regs_raw > effective_cap + soft_margin:
            violations.append(
                f"Consumer live registers ({est_regs_raw}) exceeds WG setmaxnreg cap ({effective_cap}+{soft_margin})"
            )

        reg_2cta_cliff = _align_down(hw.rf_per_sm // (2 * cta_threads), hw.reg_granularity)
        reg_margin_2cta = reg_2cta_cliff - est_regs_aligned
        reg_near_cliff = (
            abs(reg_margin_2cta) <= soft_margin
            or (est_regs_raw > effective_cap and est_regs_raw <= effective_cap + soft_margin)
            or (est_regs_raw > hw.max_regs_per_thread and est_regs_raw <= hw.max_regs_per_thread + soft_margin)
        )

        max_cta_by_warps = hw.max_warps_per_sm // num_warps
        if total_smem == 0:
            max_cta_by_smem = max_cta_by_warps
        elif total_smem > hw.c_smem_bytes:
            max_cta_by_smem = 0
        else:
            max_cta_by_smem = min(max_cta_by_warps, hw.c_smem_bytes // total_smem)

        if cta_total_regs <= 0:
            max_cta_by_reg = max_cta_by_warps
        elif cta_total_regs > hw.rf_per_sm:
            max_cta_by_reg = 0
        else:
            max_cta_by_reg = min(max_cta_by_warps, hw.rf_per_sm // cta_total_regs)

        est_cta_per_sm = min(max_cta_by_smem, max_cta_by_reg, max_cta_by_warps)
        if est_cta_per_sm < 1:
            violations.append(
                f"Zero resident CTAs/SM (smem_cta={max_cta_by_smem}, reg_cta={max_cta_by_reg})"
            )

        # ------------------------------------------------------------------
        # Law 3: Async hardware format & single SMEM physical view contract
        # ------------------------------------------------------------------
        async_contract_ok = True
        async_protocols = {"merged_ring_mbarrier", "tma_mbarrier", "cp_async_ring"}
        for eid, cs in plan.carriers.items():
            if cs.sync_protocol == "tma_mbarrier" and not hw.supports_tma:
                async_contract_ok = False
                violations.append(
                    f"Edge {eid}: sync_protocol 'tma_mbarrier' requires TMA, unsupported on {hw.arch}"
                )
            if cs.sync_protocol in async_protocols and cs.version_count >= 2:
                if cs.storage_scope != "shared.dyn":
                    async_contract_ok = False
                    violations.append(
                        f"Edge {eid}: async ring protocol {cs.sync_protocol} requires shared.dyn scope"
                    )
                if cs.absorption is not None and cs.absorption.path_kind in ("G2S", "G2R"):
                    can_async_hw = cs.absorption.can_cp_async or (
                        hw.supports_tma and cs.absorption.can_tma
                    )
                    if not can_async_hw:
                        async_contract_ok = False
                        violations.append(
                            f"Edge {eid}: async G2S ring illegal on {hw.arch} ({cs.absorption.selected_inst}, "
                            f"vec={cs.absorption.max_vec_bytes}B < 4B)"
                        )
            if cs.sync_protocol == "early_rs_release" and cs.storage_scope != "local.fragment":
                async_contract_ok = False
                violations.append(
                    f"Edge {eid}: early_rs_release is illegal for shared.dyn (SS) consumer"
                )

        # Single physical SMEM view check for fan-out loads
        for op_id, node in fg.nodes.items():
            if node.op_kind != "load":
                continue
            out_edges = fg.out_edges(op_id)
            if len(out_edges) < 2:
                continue
            smem_ring_swizzles: set[tuple[int, int, int]] = set()
            has_decoupled = False
            has_multi_slot_ring = False
            for e in out_edges:
                cs = plan.carriers.get(e.edge_id)
                if cs is None:
                    continue
                if cs.carrier_kind == "DecoupledFanOut" or cs.stop_point == "fanout_decouple":
                    has_decoupled = True
                if cs.storage_scope == "shared.dyn" and cs.version_count >= 2:
                    has_multi_slot_ring = True
                    smem_ring_swizzles.add(cs.common_swizzle)
            if has_multi_slot_ring and not has_decoupled and len(smem_ring_swizzles) > 1:
                async_contract_ok = False
                violations.append(
                    f"Fan-out load op {op_id} ({node.name}) has conflicting SMEM swizzles "
                    f"{sorted(smem_ring_swizzles)} without DecoupledFanOut"
                )

        # ------------------------------------------------------------------
        # Law 4: Periodic dependency cycle / deadlock-free verification
        # ------------------------------------------------------------------
        deadlock_free, cycle_msg = self._check_deadlock_free(fg, plan)
        if not deadlock_free:
            violations.append(cycle_msg)

        return VerificationReport(
            is_legal=len(violations) == 0,
            violations=tuple(violations),
            total_smem_bytes=total_smem,
            ring_smem_bytes=ring_smem,
            scratch_smem_bytes=scratch_smem,
            fanout_sec_smem_bytes=fanout_sec_smem,
            smem_margin_cap=smem_margin_cap,
            smem_margin_2cta=smem_margin_2cta,
            est_regs_per_thread=est_regs_raw,
            est_regs_aligned=est_regs_aligned,
            reg_2cta_cliff=reg_2cta_cliff,
            reg_margin_2cta=reg_margin_2cta,
            cta_total_regs=cta_total_regs,
            max_cta_by_smem=max_cta_by_smem,
            max_cta_by_reg=max_cta_by_reg,
            max_cta_by_warps=max_cta_by_warps,
            est_cta_per_sm=est_cta_per_sm,
            spill_risk=spill_risk,
            deadlock_free=deadlock_free,
            async_contract_ok=async_contract_ok,
            reg_near_cliff=reg_near_cliff,
        )

    @staticmethod
    def _check_deadlock_free(fg: TileFlowGraph, plan: JointPlan) -> tuple[bool, str]:
        """Check that the iter_dist == 0 dependency subgraph has no directed cycle."""
        adj: dict[int, set[int]] = {op_id: set() for op_id in fg.nodes}

        # 1. Intra-iteration RAW dataflow edges (iter_dist = 0)
        for e in fg.edges.values():
            adj[e.src_op].add(e.dst_op)

        # 2. Cross-iteration WAR edges only constrain iter_dist == 0 if version_count == 0
        for eid, cs in plan.carriers.items():
            if eid not in fg.edges:
                continue
            if cs.version_count <= 0:
                return False, f"Edge {eid} has invalid version_count={cs.version_count} (WAR deadlock)"

        # 3. Same-WarpGroup explicit issue_order edges (iter_dist = 0)
        by_wg: dict[int, list[tuple[int, int]]] = {}
        for op_id, ns in plan.node_states.items():
            if op_id in fg.nodes:
                by_wg.setdefault(ns.warpgroup_id, []).append((ns.issue_order, op_id))
        for wg_id, items in by_wg.items():
            items.sort()
            for i in range(len(items) - 1):
                ord_a, u = items[i]
                ord_b, v = items[i + 1]
                if ord_a < ord_b:
                    adj[u].add(v)

        # Standard 3-color DFS cycle detection on iter_dist == 0 graph
        # 0 = unvisited, 1 = visiting, 2 = done
        color: dict[int, int] = {op_id: 0 for op_id in fg.nodes}

        def dfs(u: int) -> bool:
            color[u] = 1
            for v in adj[u]:
                if color[v] == 1:
                    return False
                if color[v] == 0 and not dfs(v):
                    return False
            color[u] = 2
            return True

        for op_id in fg.nodes:
            if color[op_id] == 0:
                if not dfs(op_id):
                    return (
                        False,
                        f"Zero-iteration-distance dependency cycle detected near op {op_id} (deadlock)",
                    )
        return True, ""
