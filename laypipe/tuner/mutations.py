"""10 Symmetric Joint Mutation Operators (5 Pipeline + 3 BPP + 2 Coupled Saddle Jumps)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Sequence

from laypipe.bpp import BppPlanBundle, StopCandidate
from laypipe.ir import CarrierSpec, JointPlan, NodeState, RepackSpec, TileFlowGraph
from laypipe.schedule import UnifiedVerifier, VerifiedPlan

ALL_MOVE_NAMES: tuple[str, ...] = (
    # 5 Pipeline local moves
    "move_stage",
    "move_wg_role",
    "move_order",
    "move_version",
    "move_copy_backend",
    # 3 BPP layout moves
    "bpp_stop_point",
    "bpp_perm_dir",
    "fanout_decouple",
    # 2 Cross-dimensional coupled saddle-jump moves
    "coupled_storage_reg",
    "coupled_perm_stage",
)


@dataclass(frozen=True, slots=True)
class MutatedProposal:
    """One verified candidate produced by a named symmetric move."""

    move_name: str
    parent_fp: str
    verified: VerifiedPlan


def _recompute_repacks(
    base_plan: JointPlan,
    new_carriers: dict[int, CarrierSpec],
    extra_repacks: Sequence[RepackSpec] = (),
) -> tuple[RepackSpec, ...]:
    """Keep RepackSpecs synchronized with carriers whose stop_point == stop2_prepack_hbm."""
    has_prepack = any(cs.stop_point == "stop2_prepack_hbm" for cs in new_carriers.values())
    if not has_prepack:
        return ()
    if extra_repacks:
        return tuple(extra_repacks)
    return base_plan.repacks


def _apply_stage_to_carriers(
    carriers: dict[int, CarrierSpec],
    new_stage: int,
    *,
    is_ws: bool,
    supports_tma: bool = True,
) -> dict[int, CarrierSpec]:
    slots = 1 if new_stage <= 1 else (new_stage if is_ws else max(1, new_stage - 1))
    async_proto = "merged_ring_mbarrier" if supports_tma else "cp_async_ring"
    out: dict[int, CarrierSpec] = {}
    for eid, cs in carriers.items():
        if cs.storage_scope == "shared.dyn" and cs.carrier_kind in (
            "RingSMEM",
            "DecoupledFanOut",
            "PrepackHBM",
        ):
            sync = async_proto if slots >= 2 else "none"
            out[eid] = dataclasses.replace(cs, version_count=slots, sync_protocol=sync)
        else:
            out[eid] = cs
    return out


class SymmetricMutationEngine:
    """Generates legal neighbors of top JointPlans across all 10 symmetric moves."""

    def __init__(
        self,
        verifier: UnifiedVerifier | None = None,
        bpp_bundle: BppPlanBundle | None = None,
        stage_choices: tuple[int, ...] = (1, 2, 3, 4),
        topology_choices: tuple[str, ...] = ("single_wg", "overlap", "ws_1cons", "ws_2cons"),
        ws_reg_profiles: tuple[tuple[int, int], ...] = ((40, 232), (40, 160), (24, 240), (24, 160)),
    ) -> None:
        self.verifier = verifier or UnifiedVerifier()
        self.bpp_bundle = bpp_bundle
        self.stage_choices = stage_choices
        if not self.verifier.hw.supports_warp_specialization:
            non_ws = tuple(t for t in topology_choices if not t.startswith("ws_"))
            self.topology_choices = non_ws if non_ws else ("single_wg", "overlap")
            self.ws_reg_profiles = ()
        else:
            self.topology_choices = topology_choices
            self.ws_reg_profiles = ws_reg_profiles
        self._conflict_choices: dict[int, tuple[StopCandidate, ...]] = {}
        if bpp_bundle is not None:
            for cr in bpp_bundle.conflict_results:
                self._conflict_choices[cr.edge_id] = cr.candidates

    def propose_neighbors(
        self,
        fg: TileFlowGraph,
        parent: JointPlan,
        *,
        existing_fps: set[str] | None = None,
        allowed_moves: Sequence[str] | None = None,
    ) -> list[MutatedProposal]:
        """Apply all (or selected) symmetric moves to `parent` and return verified legal neighbors."""
        moves = tuple(allowed_moves) if allowed_moves is not None else ALL_MOVE_NAMES
        seen = set(existing_fps) if existing_fps is not None else set()
        parent_fp = parent.fingerprint()
        seen.add(parent_fp)

        raw_proposals: list[tuple[str, JointPlan]] = []

        if "move_stage" in moves:
            raw_proposals.extend(("move_stage", p) for p in self._move_stage(parent))
        if "move_wg_role" in moves:
            raw_proposals.extend(("move_wg_role", p) for p in self._move_wg_role(fg, parent))
        if "move_order" in moves:
            raw_proposals.extend(("move_order", p) for p in self._move_order(fg, parent))
        if "move_version" in moves:
            raw_proposals.extend(("move_version", p) for p in self._move_version(parent))
        if "move_copy_backend" in moves:
            raw_proposals.extend(("move_copy_backend", p) for p in self._move_copy_backend(parent))
        if "bpp_stop_point" in moves:
            raw_proposals.extend(("bpp_stop_point", p) for p in self._move_bpp_stop_point(parent))
        if "bpp_perm_dir" in moves:
            raw_proposals.extend(("bpp_perm_dir", p) for p in self._move_bpp_perm_dir(fg, parent))
        if "fanout_decouple" in moves:
            raw_proposals.extend(("fanout_decouple", p) for p in self._move_fanout_decouple(fg, parent))
        if "coupled_storage_reg" in moves:
            raw_proposals.extend(
                ("coupled_storage_reg", p) for p in self._move_coupled_storage_reg(fg, parent)
            )
        if "coupled_perm_stage" in moves:
            raw_proposals.extend(
                ("coupled_perm_stage", p) for p in self._move_coupled_perm_stage(fg, parent)
            )

        accepted: list[MutatedProposal] = []
        for move_name, cand in raw_proposals:
            fp = cand.fingerprint()
            if fp in seen:
                continue
            seen.add(fp)
            rep = self.verifier.verify(fg, cand)
            if rep.is_legal:
                accepted.append(
                    MutatedProposal(
                        move_name=move_name,
                        parent_fp=parent_fp,
                        verified=VerifiedPlan(plan=cand, report=rep),
                    )
                )
        return accepted

    # ------------------------------------------------------------------
    # 1..5: Pipeline local moves
    # ------------------------------------------------------------------
    def _move_stage(self, parent: JointPlan) -> list[JointPlan]:
        out: list[JointPlan] = []
        is_ws = parent.topology.startswith("ws_")
        supports_tma = self.verifier.hw.supports_tma
        for d in self.stage_choices:
            if d == parent.pipeline_stages or (is_ws and d < 2):
                continue
            new_carriers = _apply_stage_to_carriers(
                parent.carriers, d, is_ws=is_ws, supports_tma=supports_tma
            )
            out.append(
                dataclasses.replace(
                    parent,
                    carriers=new_carriers,
                    pipeline_stages=d,
                    predicted_regime_cycles=(),
                    plan_tag=f"{parent.plan_tag}|m_stage_d{d}",
                )
            )
        return out

    def _move_wg_role(self, fg: TileFlowGraph, parent: JointPlan) -> list[JointPlan]:
        out: list[JointPlan] = []
        supports_ws = self.verifier.hw.supports_warp_specialization
        supports_tma = self.verifier.hw.supports_tma
        for topo in self.topology_choices:
            if topo == parent.topology:
                continue
            is_ws = topo.startswith("ws_")
            if is_ws and not supports_ws:
                continue
            if is_ws and parent.pipeline_stages < 2:
                continue
            warps = 8 if topo == "ws_1cons" else (12 if topo == "ws_2cons" else (16 if topo == "ws_3cons" else parent.num_warps))
            profiles = self.ws_reg_profiles if is_ws else ((255, 255),)
            for prod_r, cons_r in profiles:
                new_nodes: dict[int, NodeState] = {}
                for op_id, ns in parent.node_states.items():
                    node = fg.nodes.get(op_id)
                    if is_ws and node is not None:
                        wg = 0 if node.op_kind == "load" else 1
                        rq = prod_r if wg == 0 else cons_r
                    else:
                        wg = 0
                        rq = cons_r
                    new_nodes[op_id] = dataclasses.replace(ns, warpgroup_id=wg, reg_quota=rq)
                new_carriers = _apply_stage_to_carriers(
                    parent.carriers,
                    parent.pipeline_stages,
                    is_ws=is_ws,
                    supports_tma=supports_tma,
                )
                out.append(
                    dataclasses.replace(
                        parent,
                        node_states=new_nodes,
                        carriers=new_carriers,
                        num_warps=warps,
                        topology=topo,
                        predicted_regime_cycles=(),
                        plan_tag=f"{parent.plan_tag}|m_wg_{topo}_{prod_r}_{cons_r}",
                    )
                )
        return out

    def _move_order(self, fg: TileFlowGraph, parent: JointPlan) -> list[JointPlan]:
        out: list[JointPlan] = []
        for eid, cs in parent.carriers.items():
            edge = fg.edges.get(eid)
            if edge is None or not edge.relocatable or cs.storage_scope != "local.fragment":
                continue
            new_sync = "none" if cs.sync_protocol == "early_rs_release" else "early_rs_release"
            new_carriers = dict(parent.carriers)
            new_carriers[eid] = dataclasses.replace(cs, sync_protocol=new_sync)
            out.append(
                dataclasses.replace(
                    parent,
                    carriers=new_carriers,
                    predicted_regime_cycles=(),
                    plan_tag=f"{parent.plan_tag}|m_order_e{eid}_{new_sync}",
                )
            )
        return out

    def _move_version(self, parent: JointPlan) -> list[JointPlan]:
        out: list[JointPlan] = []
        for eid, cs in parent.carriers.items():
            if cs.storage_scope != "shared.dyn" or cs.carrier_kind not in (
                "RingSMEM",
                "DecoupledFanOut",
                "PrepackHBM",
            ):
                continue
            for delta in (-1, +1):
                nv = cs.version_count + delta
                if nv < 1 or nv > 4:
                    continue
                new_carriers = dict(parent.carriers)
                async_proto = (
                    "merged_ring_mbarrier" if self.verifier.hw.supports_tma else "cp_async_ring"
                )
                new_carriers[eid] = dataclasses.replace(
                    cs,
                    version_count=nv,
                    sync_protocol=async_proto if nv >= 2 else "none",
                )
                out.append(
                    dataclasses.replace(
                        parent,
                        carriers=new_carriers,
                        predicted_regime_cycles=(),
                        plan_tag=f"{parent.plan_tag}|m_ver_e{eid}_v{nv}",
                    )
                )
        return out

    def _move_copy_backend(self, parent: JointPlan) -> list[JointPlan]:
        out: list[JointPlan] = []
        for eid, cs in parent.carriers.items():
            if cs.storage_scope != "shared.dyn" or cs.version_count < 2:
                continue
            # Toggle swizzle width B in {1, 2, 3} preserving M and S
            cur_b, cur_m, cur_s = cs.common_swizzle
            if cur_m > 0:
                for nb in (1, 2, 3):
                    if nb == cur_b:
                        continue
                    new_carriers = dict(parent.carriers)
                    new_carriers[eid] = dataclasses.replace(cs, common_swizzle=(nb, cur_m, cur_s))
                    out.append(
                        dataclasses.replace(
                            parent,
                            carriers=new_carriers,
                            predicted_regime_cycles=(),
                            plan_tag=f"{parent.plan_tag}|m_swz_e{eid}_b{nb}",
                        )
                    )
        return out

    # ------------------------------------------------------------------
    # 6..8: BPP layout moves
    # ------------------------------------------------------------------
    def _move_bpp_stop_point(self, parent: JointPlan) -> list[JointPlan]:
        out: list[JointPlan] = []
        is_ws = parent.topology.startswith("ws_")
        for eid, cands in self._conflict_choices.items():
            if eid not in parent.carriers:
                continue
            cur = parent.carriers[eid]
            for sc in cands:
                if (
                    sc.stop_point == cur.stop_point
                    and sc.carrier_spec.storage_scope == cur.storage_scope
                ):
                    continue
                new_carriers = dict(parent.carriers)
                new_carriers[eid] = sc.carrier_spec
                new_carriers = _apply_stage_to_carriers(
                    new_carriers,
                    parent.pipeline_stages,
                    is_ws=is_ws,
                    supports_tma=self.verifier.hw.supports_tma,
                )
                repacks = _recompute_repacks(
                    parent,
                    new_carriers,
                    (sc.repack_spec,) if sc.repack_spec is not None else (),
                )
                out.append(
                    dataclasses.replace(
                        parent,
                        carriers=new_carriers,
                        repacks=repacks,
                        predicted_regime_cycles=(),
                        plan_tag=f"{parent.plan_tag}|m_stop_e{eid}_{sc.stop_point}",
                    )
                )
        return out

    def _move_bpp_perm_dir(self, fg: TileFlowGraph, parent: JointPlan) -> list[JointPlan]:
        """Switch propagation direction or repack variant (e.g. packed <-> vector, lhs <-> rhs)."""
        out: list[JointPlan] = []
        # 1. Switch between repack variants (e.g. packed <-> vector) if BPP bundle provides them
        for eid, cands in self._conflict_choices.items():
            if eid not in parent.carriers:
                continue
            prepacks = [sc for sc in cands if sc.repack_spec is not None]
            if len(prepacks) >= 2:
                for sc in prepacks:
                    new_carriers = dict(parent.carriers)
                    new_carriers[eid] = sc.carrier_spec
                    out.append(
                        dataclasses.replace(
                            parent,
                            carriers=new_carriers,
                            repacks=(sc.repack_spec,),
                            predicted_regime_cycles=(),
                            plan_tag=f"{parent.plan_tag}|m_pdir_e{eid}_{sc.repack_spec.variant}",
                        )
                    )

        # 2. Swap RingSMEM <-> RegDirect on auxiliary load edges (e.g. scale / gate direction)
        for eid, cs in parent.carriers.items():
            edge = fg.edges.get(eid)
            if edge is None or edge.operand_role not in ("gate", "scale"):
                continue
            new_carriers = dict(parent.carriers)
            if cs.storage_scope == "shared.dyn":
                new_carriers[eid] = CarrierSpec(
                    edge_id=eid,
                    carrier_kind="RegDirect",
                    stop_point="stop1b_g2r",
                    version_count=1,
                    storage_scope="local.fragment",
                    sync_protocol="none",
                    absorption=cs.absorption,
                )
            else:
                slots = max(1, parent.pipeline_stages - 1) if parent.pipeline_stages >= 2 else 1
                async_proto = (
                    "merged_ring_mbarrier" if self.verifier.hw.supports_tma else "cp_async_ring"
                )
                new_carriers[eid] = CarrierSpec(
                    edge_id=eid,
                    carrier_kind="RingSMEM",
                    stop_point="stop1a_s2r",
                    version_count=slots,
                    storage_scope="shared.dyn",
                    sync_protocol=async_proto if slots >= 2 else "none",
                    absorption=cs.absorption,
                    common_swizzle=(3, 3, 3),
                )
            out.append(
                dataclasses.replace(
                    parent,
                    carriers=new_carriers,
                    predicted_regime_cycles=(),
                    plan_tag=f"{parent.plan_tag}|m_pdir_swap_e{eid}",
                )
            )
        return out

    def _move_fanout_decouple(self, fg: TileFlowGraph, parent: JointPlan) -> list[JointPlan]:
        out: list[JointPlan] = []
        is_ws = parent.topology.startswith("ws_")
        for op_id, node in fg.nodes.items():
            if node.op_kind != "load" or not fg.is_fanout(op_id):
                continue
            outs = fg.out_edges(op_id)
            eid0 = outs[0].edge_id
            if eid0 not in parent.carriers:
                continue
            cur = parent.carriers[eid0]
            new_carriers = dict(parent.carriers)
            if cur.carrier_kind == "DecoupledFanOut":
                new_carriers[eid0] = CarrierSpec(
                    edge_id=eid0,
                    carrier_kind="ScratchSMEM",
                    stop_point="stop0_cvt",
                    version_count=1,
                    storage_scope="shared.dyn",
                    sync_protocol="explicit_bar_cvt",
                    absorption=cur.absorption,
                )
            else:
                slots = parent.pipeline_stages if is_ws else max(2, parent.pipeline_stages - 1)
                async_proto = (
                    "merged_ring_mbarrier" if self.verifier.hw.supports_tma else "cp_async_ring"
                )
                new_carriers[eid0] = CarrierSpec(
                    edge_id=eid0,
                    carrier_kind="DecoupledFanOut",
                    stop_point="fanout_decouple",
                    version_count=slots,
                    storage_scope="shared.dyn",
                    sync_protocol=async_proto,
                    absorption=cur.absorption,
                )
            out.append(
                dataclasses.replace(
                    parent,
                    carriers=new_carriers,
                    predicted_regime_cycles=(),
                    plan_tag=f"{parent.plan_tag}|m_fanout_op{op_id}",
                )
            )
        return out

    # ------------------------------------------------------------------
    # 9..10: Cross-dimensional Coupled Saddle-Jump Moves!
    # ------------------------------------------------------------------
    def _move_coupled_storage_reg(self, fg: TileFlowGraph, parent: JointPlan) -> list[JointPlan]:
        """Saddle Jump A (Exp 3A/3B): Toggle Relocatable RS <-> SS + reset topology/setmaxnreg + stages."""
        out: list[JointPlan] = []
        reloc_eids = [eid for eid, e in sorted(fg.edges.items()) if e.relocatable and eid in parent.carriers]
        if not reloc_eids:
            return out

        for eid in reloc_eids:
            cur = parent.carriers[eid]
            flip_to_ss = cur.storage_scope == "local.fragment"
            new_cs = (
                CarrierSpec(eid, "ScratchSMEM", "stop1a_s2r", 1, "shared.dyn", "none")
                if flip_to_ss
                else CarrierSpec(eid, "RegDirect", "paired_onchip", 1, "local.fragment", "early_rs_release")
            )

            # Simultaneously jump topology/reg_quota & stage depth
            if self.verifier.hw.supports_warp_specialization:
                target_configs = (
                    [("overlap", 2, 255, 255), ("ws_1cons", 2, 40, 232), ("ws_2cons", 2, 24, 240)]
                    if flip_to_ss
                    else [("ws_2cons", 3, 24, 240), ("ws_1cons", 3, 40, 232), ("single_wg", 2, 255, 255)]
                )
            else:
                # Non-WS architectures (e.g. A100 sm_80): couple RS<->SS with cp.async stage depth
                target_configs = (
                    [("overlap", 2, 255, 255), ("single_wg", 2, 255, 255), ("single_wg", 3, 255, 255)]
                    if flip_to_ss
                    else [("single_wg", 3, 255, 255), ("single_wg", 4, 255, 255), ("overlap", 2, 255, 255)]
                )
            for topo, stage_d, prod_r, cons_r in target_configs:
                is_ws = topo.startswith("ws_")
                warps = 8 if topo == "ws_1cons" else (12 if topo == "ws_2cons" else parent.num_warps)
                new_nodes: dict[int, NodeState] = {}
                for op_id, ns in parent.node_states.items():
                    node = fg.nodes.get(op_id)
                    if is_ws and node is not None:
                        wg = 0 if node.op_kind == "load" else 1
                        rq = prod_r if wg == 0 else cons_r
                    else:
                        wg = 0
                        rq = cons_r
                    new_nodes[op_id] = dataclasses.replace(ns, warpgroup_id=wg, reg_quota=rq)

                new_carriers = _apply_stage_to_carriers(
                    parent.carriers,
                    stage_d,
                    is_ws=is_ws,
                    supports_tma=self.verifier.hw.supports_tma,
                )
                new_carriers[eid] = new_cs
                mode_lbl = "SS" if flip_to_ss else "RS"
                out.append(
                    dataclasses.replace(
                        parent,
                        node_states=new_nodes,
                        carriers=new_carriers,
                        num_warps=warps,
                        topology=topo,
                        pipeline_stages=stage_d,
                        predicted_regime_cycles=(),
                        plan_tag=f"{parent.plan_tag}|jump_sr_{mode_lbl}_{topo}_d{stage_d}",
                    )
                )
        return out

    def _move_coupled_perm_stage(self, fg: TileFlowGraph, parent: JointPlan) -> list[JointPlan]:
        """Saddle Jump B (Exp 4 / Exp 2A): Switch stop-point/carrier AND adjust pipeline_stages together."""
        out: list[JointPlan] = []
        is_ws = parent.topology.startswith("ws_")

        # 1. Jump across BPP stop-points x stage depths simultaneously
        for eid, cands in self._conflict_choices.items():
            if eid not in parent.carriers:
                continue
            for sc in cands:
                for d in self.stage_choices:
                    if d == parent.pipeline_stages and sc.stop_point == parent.carriers[eid].stop_point:
                        continue
                    if is_ws and d < 2:
                        continue
                    new_carriers = dict(parent.carriers)
                    new_carriers[eid] = sc.carrier_spec
                    new_carriers = _apply_stage_to_carriers(
                        new_carriers,
                        d,
                        is_ws=is_ws,
                        supports_tma=self.verifier.hw.supports_tma,
                    )
                    repacks = _recompute_repacks(
                        parent,
                        new_carriers,
                        (sc.repack_spec,) if sc.repack_spec is not None else (),
                    )
                    out.append(
                        dataclasses.replace(
                            parent,
                            carriers=new_carriers,
                            repacks=repacks,
                            pipeline_stages=d,
                            predicted_regime_cycles=(),
                            plan_tag=f"{parent.plan_tag}|jump_ps_e{eid}_{sc.stop_point}_d{d}",
                        )
                    )

        # 2. Also jump auxiliary gate/scale edges (RingSMEM <-> RegDirect) x stage_depth (Exp 2A / Exp 4)
        for eid, cs in parent.carriers.items():
            edge = fg.edges.get(eid)
            if edge is None or edge.operand_role not in ("gate", "scale"):
                continue
            for d in self.stage_choices:
                if d == parent.pipeline_stages or (is_ws and d < 2):
                    continue
                new_carriers = _apply_stage_to_carriers(
                    parent.carriers,
                    d,
                    is_ws=is_ws,
                    supports_tma=self.verifier.hw.supports_tma,
                )
                if cs.storage_scope == "shared.dyn":
                    # Evict from SMEM ring to unlock deeper pipeline (Exp 2A s=4!)
                    new_carriers[eid] = CarrierSpec(
                        edge_id=eid,
                        carrier_kind="RegDirect",
                        stop_point="stop1b_g2r",
                        version_count=1,
                        storage_scope="local.fragment",
                        sync_protocol="none",
                        absorption=cs.absorption,
                    )
                else:
                    # Move into SMEM ring when increasing pipeline stages (Exp 1A/4 s=3!)
                    slots = d if is_ws else max(1, d - 1)
                    async_proto = (
                        "merged_ring_mbarrier" if self.verifier.hw.supports_tma else "cp_async_ring"
                    )
                    new_carriers[eid] = CarrierSpec(
                        edge_id=eid,
                        carrier_kind="RingSMEM",
                        stop_point="stop1a_s2r",
                        version_count=slots,
                        storage_scope="shared.dyn",
                        sync_protocol=async_proto if slots >= 2 else "none",
                        absorption=cs.absorption,
                        common_swizzle=(3, 3, 3),
                    )
                out.append(
                    dataclasses.replace(
                        parent,
                        carriers=new_carriers,
                        pipeline_stages=d,
                        predicted_regime_cycles=(),
                        plan_tag=f"{parent.plan_tag}|jump_aux_e{eid}_d{d}",
                    )
                )
        return out
