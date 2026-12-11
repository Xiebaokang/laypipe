"""Extended hybrid F2 layout algebra, ELL, Filtration Factorization, and Copy-Absorption Analyzer."""

from .copy_analyzer import CopyAbsorptionReport, HierarchicalCopyAnalyzer, S2RPortSpec
from .ell import (
    ExtendedLinearLayout,
    HardwareFiltration,
    MemoryDomain,
    SubBytePackingOp,
    f2_submatrix_rank,
    leading_contiguous_vec_bits,
)
from .f2_matrix import F2Matrix, LinearLayout
from .filtration import FiltrationFactorizationResult, FiltrationFactorizer
from .hybrid_stride import HybridAddressMap

__all__ = [
    "CopyAbsorptionReport",
    "ExtendedLinearLayout",
    "F2Matrix",
    "FiltrationFactorizationResult",
    "FiltrationFactorizer",
    "HardwareFiltration",
    "HierarchicalCopyAnalyzer",
    "HybridAddressMap",
    "LinearLayout",
    "MemoryDomain",
    "S2RPortSpec",
    "SubBytePackingOp",
    "f2_submatrix_rank",
    "leading_contiguous_vec_bits",
]
