"""First-class symmetric JointIR data structures (NodeState, CarrierSpec, JointPlan)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Literal

from laypipe.algebra import CopyAbsorptionReport, F2Matrix, HybridAddressMap, LinearLayout

CarrierKind = Literal[
    "RegDirect",
    "RingSMEM",
    "ScratchSMEM",
    "PrepackHBM",
    "DecoupledFanOut",
    "FiltrationSHFL",
]
StopPointKind = Literal[
    "stop0_cvt",
    "stop1a_s2r",
    "stop1b_g2r",
    "stop1c_g2s",
    "stop1c_filtration_shfl",
    "stop1c_prestore_shfl",
    "stop1d_carrier_duality",
    "stop2_prepack_hbm",
    "paired_onchip",
    "fanout_decouple",
]


@dataclass(frozen=True, slots=True)
class NodeState:
    """First-class state of compute/anchor node u in JointPlan."""

    op_id: int
    op_kind: str
    layout: LinearLayout | None = None
    perm_pi: F2Matrix | None = None
    warpgroup_id: int = 0
    issue_order: int = 0
    reg_quota: int = 128


@dataclass(frozen=True, slots=True)
class CarrierSpec:
    """First-class state of tensor edge e unifying Layout stop-point & Pipeline buffer."""

    edge_id: int
    carrier_kind: CarrierKind
    stop_point: StopPointKind
    version_count: int = 1
    storage_scope: str = "local.fragment"
    sync_protocol: str = "none"
    absorption: CopyAbsorptionReport | None = None
    repack_matrix_a: F2Matrix | None = None
    repack_hbm_map: HybridAddressMap | None = None
    common_swizzle: tuple[int, int, int] = (0, 0, 0)
    store_vec_bytes: int | None = None
    # Stage 2 Stop 1c (Filtration Factorization) & Copy Materialization metadata
    shfl_rounds: int = 0
    shfl_bfly_masks: tuple[tuple[int, int, int], ...] = ()
    filtration_m_mid: F2Matrix | None = None
    filtration_p_prop: F2Matrix | None = None
    uses_ldsm_trans: bool = False
    materialized_copy_mode: str = "auto"
    # Optional target boundary identity when Direction 2/3 propagates absorption
    # onto a non-origin op/edge (e.g., cross-branch sibling Load or downstream Store).
    target_op_id: int | None = None
    target_edge_id: int | None = None


@dataclass(frozen=True, slots=True)
class RepackSpec:
    """Exact offline HBM repack specification emitted for Dual Codegen."""

    input_op_id: int
    tensor_name: str
    elem_bits: int
    tile_shape: tuple[int, ...]
    full_shape: tuple[int, ...]
    orig_hbm_map: HybridAddressMap
    target_matrix_a: F2Matrix | None = None
    target_hbm_map: HybridAddressMap | None = None
    reuse_count_r: int = 1
    variant: str = "packed"  # "marlin_4bit" | "packed" | "vector"


@dataclass(frozen=True, slots=True)
class JointPlan:
    """Atomic unit for verification, caching, tuning, and Dual Codegen."""

    graph_name: str
    node_states: dict[int, NodeState]
    carriers: dict[int, CarrierSpec]
    repacks: tuple[RepackSpec, ...] = ()
    predicted_regime_cycles: tuple[float, ...] = ()
    num_warps: int = 8
    topology: str = "single_wg"
    pipeline_stages: int = 1
    scratch_smem_bytes: int = 0
    base_regs_per_thread: int = 48
    extra_addr_regs: int = 0
    plan_tag: str = ""
    post_ws_schedule: str = "none"  # "none" | "async_wg" | "pingpong_async"
    tile_shape: tuple[int, ...] = ()

    def fingerprint(self, arch: str = "sm_90a") -> str:
        payload = {
            "graph": self.graph_name,
            "arch": arch,
            "num_warps": self.num_warps,
            "topology": self.topology,
            "pipeline_stages": self.pipeline_stages,
            "scratch_smem_bytes": self.scratch_smem_bytes,
            "nodes": [
                {
                    "id": op_id,
                    "kind": ns.op_kind,
                    "wg": ns.warpgroup_id,
                    "order": ns.issue_order,
                    "reg": ns.reg_quota,
                    "layout": list(ns.layout.matrix.cols) if ns.layout else None,
                    "perm": list(ns.perm_pi.cols) if ns.perm_pi else None,
                }
                for op_id, ns in sorted(self.node_states.items())
            ],
            "carriers": [
                {
                    "id": eid,
                    "kind": cs.carrier_kind,
                    "stop": cs.stop_point,
                    "ver": cs.version_count,
                    "scope": cs.storage_scope,
                    "sync": cs.sync_protocol,
                    "swz": list(cs.common_swizzle),
                    "repack_a": list(cs.repack_matrix_a.cols) if cs.repack_matrix_a else None,
                    **(
                        {
                            "shfl_r": cs.shfl_rounds,
                            "shfl_m": [list(x) for x in cs.shfl_bfly_masks],
                        }
                        if cs.shfl_rounds > 0
                        else {}
                    ),
                    **(
                        {
                            "target_op": cs.target_op_id,
                            "target_edge": cs.target_edge_id,
                        }
                        if (cs.target_op_id is not None or cs.target_edge_id is not None)
                        else {}
                    ),
                }
                for eid, cs in sorted(self.carriers.items())
            ],
            "repacks": [
                {
                    "op": rp.input_op_id,
                    "bits": rp.elem_bits,
                    "variant": rp.variant,
                    "a": list(rp.target_matrix_a.cols) if rp.target_matrix_a else None,
                    "strides": (
                        list(rp.target_hbm_map.bit_strides_units)
                        if rp.target_hbm_map
                        else None
                    ),
                }
                for rp in self.repacks
            ],
        }
        if self.post_ws_schedule != "none":
            payload["post_ws_schedule"] = self.post_ws_schedule
        if self.tile_shape:
            payload["tile_shape"] = list(self.tile_shape)
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()
