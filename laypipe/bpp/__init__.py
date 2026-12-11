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
    OrbitLayoutInference,
    synthesize_widest_load_layout,
)
from .op_algebra import (
    Cost5D,
    InvarianceAction,
    InvarianceKind,
    NextPropState,
    OpAlgebraRegistry,
    OpAlgebraTrait,
    pareto_prune_5d,
)
from .orbit import (
    AnchorOrbit,
    OrbitIntersectionResult,
    OrbitIntersectionSolver,
    orbit_from_node,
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
    "AnchorOrbit",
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
    "OrbitIntersectionResult",
    "OrbitIntersectionSolver",
    "OrbitLayoutInference",
    "StopCandidate",
    "derive_coalesced_hbm_pack",
    "derive_ldmatrix_repack_matrix",
    "diagnose_conflict",
    "make_marlin_int4_anchors",
    "orbit_from_node",
    "pareto_prune_5d",
    "propagate_and_absorb",
    "synthesize_widest_load_layout",
]
