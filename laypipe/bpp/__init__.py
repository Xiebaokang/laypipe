"""Bounded Permutation Propagation (BPP) 4-stage engine and auto-Marlin derivation."""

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
from .propagator import (
    BoundedPermPropagator,
    BppConflictResult,
    BppFanOutResult,
    BppPlanBundle,
    StopCandidate,
)

__all__ = [
    "AnchorFirstInitializer",
    "BoundedPermPropagator",
    "BppConflictResult",
    "BppFanOutResult",
    "BppPlanBundle",
    "ConflictDiagnosis",
    "ConflictEdge",
    "FanOutConflict",
    "InitResult",
    "StopCandidate",
    "derive_coalesced_hbm_pack",
    "derive_ldmatrix_repack_matrix",
    "diagnose_conflict",
    "make_marlin_int4_anchors",
    "synthesize_widest_load_layout",
]
