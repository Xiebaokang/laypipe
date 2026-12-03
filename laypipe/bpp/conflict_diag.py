"""BPP Stage 2: F2 matrix conflict diagnosis (quotient peel + nullspace check)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from laypipe.algebra import F2Matrix
from laypipe.bpp.initializer import ConflictEdge

BroadcastMode = Literal["equal_broadcast", "increase_broadcast", "decrease_broadcast"]


@dataclass(frozen=True, slots=True)
class ConflictDiagnosis:
    """Exact algebraic diagnosis of a hard layout conflict edge."""

    edge_id: int
    conflict_level: str  # "none" | "reg" | "lane" | "warp" | "block" | "unsolvable"
    src_nullity: int
    dst_nullity: int
    broadcast_mode: BroadcastMode
    priority_score: float
    transform_t: F2Matrix | None
    orig_comm_cost_cyc: float
    in_loop: bool

    @property
    def requires_load_rewrite(self) -> bool:
        """When broadcast increases (dim ker src < dim ker dst), pure logical P is unsolvable."""
        return self.broadcast_mode == "increase_broadcast"


def diagnose_conflict(conflict: ConflictEdge) -> ConflictDiagnosis:
    """Diagnose conflict hierarchy & broadcast solvability via C++ F2Matrix."""
    m_src = conflict.m_src
    m_dst = conflict.m_dst

    src_nullity = m_src.nullspace_dim()
    dst_nullity = m_dst.nullspace_dim()
    if src_nullity < dst_nullity:
        bcast_mode: BroadcastMode = "increase_broadcast"
    elif src_nullity > dst_nullity:
        bcast_mode = "decrease_broadcast"
    else:
        bcast_mode = "equal_broadcast"

    # Prefer solving T = M_src^{-1} M_dst when M_src has full/sufficient image,
    # falling back to M_dst^{-1} M_src if needed.
    t_mat = m_src.invert_and_compose(m_dst)
    if t_mat is not None:
        level = m_src.quotient_level(m_dst)
    else:
        t_mat = m_dst.invert_and_compose(m_src)
        level = m_dst.quotient_level(m_src) if t_mat is not None else "unsolvable"

    # Base hardware communication cost per occurrence (cycles).
    base_comm = {
        "none": 0.0,
        "reg": 0.0,
        "lane": 24.0,  # Intra-warp SHFL / PRMT
        "warp": 96.0,  # Cross-warp STS + BAR.SYNC + LDS
        "block": 240.0,
        "unsolvable": 120.0,
    }.get(level, 96.0)

    loop_mult = 20.0 * max(1, conflict.loop_depth) if conflict.in_loop else 1.0
    orig_comm = base_comm * loop_mult

    # Priority ordering: in-loop cross-warp > in-loop intra-warp > out-of-loop.
    level_rank = {"block": 4, "warp": 3, "lane": 2, "reg": 1, "none": 0, "unsolvable": 3}.get(
        level, 2
    )
    priority = (1000.0 if conflict.in_loop else 10.0) * level_rank + orig_comm * 0.01

    return ConflictDiagnosis(
        edge_id=conflict.edge_id,
        conflict_level=level,
        src_nullity=src_nullity,
        dst_nullity=dst_nullity,
        broadcast_mode=bcast_mode,
        priority_score=priority,
        transform_t=t_mat,
        orig_comm_cost_cyc=orig_comm,
        in_loop=conflict.in_loop,
    )
