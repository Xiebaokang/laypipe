"""Unified Bounded Permutation Propagation (BPP) 3-Law Engine & Auto-Marlin Derivation."""

from .auto_marlin import (
    derive_coalesced_hbm_pack,
    derive_ldmatrix_repack_matrix,
    make_marlin_int4_anchors,
)
from .conflict_diag import ConflictDiagnosis, diagnose_conflict
from .initializer import (
    AnchorFirstInitializer,
    ConflictEdge,
    FanOutConflict,
    InitResult,
    synthesize_widest_load_layout,
)
from .op_algebra import (
    Cost5D,
    InvarianceAction,
    InvarianceKind,
    NextPropState,
    OpAlgebraRegistry,
    OpAlgebraTrait,
    contraction_bits_from_layout,
    is_pure_intra_thread_reg_rename,
    is_zero_cost_load_warp_align,
    pareto_prune_5d,
)
from .propagator import (
    BoundedPermPropagator,
    BppConflictResult,
    BppFanOutResult,
    BppPlanBundle,
    StopCandidate,
    propagate_and_absorb,
)

__all__ = [
    "AnchorFirstInitializer",
    "BoundedPermPropagator",
    "BppConflictResult",
    "BppFanOutResult",
    "BppPlanBundle",
    "ConflictDiagnosis",
    "ConflictEdge",
    "Cost5D",
    "FanOutConflict",
    "InitResult",
    "InvarianceAction",
    "InvarianceKind",
    "NextPropState",
    "OpAlgebraRegistry",
    "OpAlgebraTrait",
    "StopCandidate",
    "contraction_bits_from_layout",
    "derive_coalesced_hbm_pack",
    "derive_ldmatrix_repack_matrix",
    "diagnose_conflict",
    "is_pure_intra_thread_reg_rename",
    "is_zero_cost_load_warp_align",
    "make_marlin_int4_anchors",
    "pareto_prune_5d",
    "propagate_and_absorb",
    "synthesize_widest_load_layout",
]
