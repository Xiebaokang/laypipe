"""Symmetric TileFlowGraph IR shared across BPP, Schedule Constructor, and Tuner."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal

from laypipe.algebra import ExtendedLinearLayout, F2Matrix, HybridAddressMap, LinearLayout, MemoryDomain

MutabilityKind = Literal["static_weight", "dynamic_act", "output_abi"]
DualModeKind = Literal["none", "copy_g2r_or_g2s", "wgmma_a_rs_or_ss"]
OpKind = Literal[
    "load",
    "wgmma",
    "mma",
    "lop3_dequant",
    "fp4_dequant",
    "elem",
    "cast",
    "reshape",
    "broadcast",
    "reduce",
    "view",
    "store",
]


@dataclass(frozen=True, slots=True)
class TensorBoundaryAttr:
    """Explicit physical tensor contract governing HBM penetration & repack."""

    mutability: MutabilityKind
    hbm_map: HybridAddressMap | None = None
    elem_bits: int = 16
    reuse_count_r: int = 1
    allow_reduction_reorder: bool = True
    traffic_fraction: float = 1.0
    tile_shape: tuple[int, ...] = ()
    full_shape: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class FlowNode:
    """A single tile-level operator or memory boundary anchor in TileFlowGraph."""

    op_id: int
    name: str
    op_kind: OpKind
    in_loop: bool = True
    loop_depth: int = 1
    anchor_layout: LinearLayout | None = None
    boundary_attr: TensorBoundaryAttr | None = None
    allow_ldsm_trans: bool = False
    contraction_dim: str | None = None
    free_dims: tuple[str, ...] = ()
    # Optional consumer S2R matrix when this node consumes an SMEM tile directly.
    s2r_layout: LinearLayout | None = None
    # Optional ldmatrix reference layout when hardware ldmatrix anchor is active.
    ldmatrix_layout: LinearLayout | None = None
    # Optional altered downstream store layout when propagating perm through this op.
    permuted_store_layout: LinearLayout | None = None
    # Stage 0 Unified ELL + Stage 1 Orbit equivalence freedoms + Stage 2 View matrix.
    ell: ExtendedLinearLayout | None = None
    orbit_freedoms: tuple[str, ...] = ()
    view_matrix: F2Matrix | None = None


@dataclass(frozen=True, slots=True)
class FlowEdge:
    """A tensor dataflow edge connecting producer src_op -> consumer dst_op."""

    edge_id: int
    src_op: int
    dst_op: int
    operand_role: str = "data"  # "lhs" | "rhs" | "scale" | "gate" | "out" | "data"
    tile_bytes: int = 0
    elem_bits: int = 16
    relocatable: bool = False
    in_loop: bool = True
    # Stage 0 Default Memory Domain tags (materialized in Stage 2).
    domain: MemoryDomain = "reg"
    dual_mode_kind: DualModeKind = "none"
    is_transposed: bool = False


@dataclass
class TileFlowGraph:
    """Loop-carried tile-level DAG for symmetric Layout x Pipeline co-optimization."""

    name: str
    nodes: dict[int, FlowNode] = field(default_factory=dict)
    edges: dict[int, FlowEdge] = field(default_factory=dict)

    def add_node(self, node: FlowNode) -> FlowNode:
        if node.op_id in self.nodes:
            raise ValueError(f"Duplicate op_id: {node.op_id}")
        self.nodes[node.op_id] = node
        return node

    def add_edge(self, edge: FlowEdge) -> FlowEdge:
        if edge.edge_id in self.edges:
            raise ValueError(f"Duplicate edge_id: {edge.edge_id}")
        if edge.src_op not in self.nodes or edge.dst_op not in self.nodes:
            raise ValueError(f"Edge {edge.edge_id} references unknown op_id")
        self.edges[edge.edge_id] = edge
        return edge

    def in_edges(self, op_id: int) -> list[FlowEdge]:
        return [e for e in self.edges.values() if e.dst_op == op_id]

    def out_edges(self, op_id: int) -> list[FlowEdge]:
        return [e for e in self.edges.values() if e.src_op == op_id]

    def is_fanout(self, op_id: int) -> bool:
        return len(self.out_edges(op_id)) >= 2

    def topological_order(self) -> list[int]:
        indeg: dict[int, int] = {op_id: 0 for op_id in self.nodes}
        for e in self.edges.values():
            indeg[e.dst_op] += 1
        ready = sorted([op_id for op_id, d in indeg.items() if d == 0])
        order: list[int] = []
        while ready:
            cur = ready.pop(0)
            order.append(cur)
            for e in self.out_edges(cur):
                indeg[e.dst_op] -= 1
                if indeg[e.dst_op] == 0:
                    ready.append(e.dst_op)
                    ready.sort()
        if len(order) != len(self.nodes):
            raise ValueError("TileFlowGraph contains a cycle")
        return order

    def find_upstream_load(self, start_op_id: int) -> FlowNode | None:
        """Walks backward along primary dataflow to locate the feeding load node."""
        visited: set[int] = set()
        stack = [start_op_id]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            node = self.nodes[cur]
            if node.op_kind == "load":
                return node
            for e in self.in_edges(cur):
                stack.append(e.src_op)
        return None

    def find_downstream_stores(self, start_op_id: int) -> list[FlowNode]:
        """Walks forward along dataflow to collect all reachable store ABI nodes."""
        visited: set[int] = set()
        stack = [start_op_id]
        stores: list[FlowNode] = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            node = self.nodes[cur]
            if node.op_kind == "store":
                stores.append(node)
                continue
            for e in self.out_edges(cur):
                stack.append(e.dst_op)
        return stores

    def initialize_default_domains(self, hw: Any = None) -> dict[int, MemoryDomain]:
        """Stage 0 Default Domain Initialization (breaks Copy-hierarchy <-> Layout circularity).

        Rules:
          - Default `reg` domain: all intermediate compute outputs (elem/cast/reduce/dequant/mma-out)
            and logical output of HBM Copy (anchored to HBM stride=1 contiguous vectorization);
          - Hardware-pinned `smem_fixed` domain: Hopper WGMMA right operand B (`rhs`);
          - Deferred `dual_mode` edges (materialized in Stage 2):
              * `copy_g2r_or_g2s`: HBM Load edges (g2r vs g2s+Swizzle+LDSM.T decided in Stage 2);
              * `wgmma_a_rs_or_ss`: Hopper WGMMA operand A (`lhs` / relocatable -> RS vs SS).
        """
        supports_wgmma = bool(getattr(hw, "supports_wgmma", True)) if hw is not None else True
        mma_b_tiers = (
            getattr(hw, "mma_isa_b_tiers", ("smem",) if supports_wgmma else ("reg",))
            if hw is not None
            else ("smem",)
        )
        mma_a_tiers = (
            getattr(hw, "mma_isa_a_tiers", ("reg", "smem") if supports_wgmma else ("reg",))
            if hw is not None
            else ("reg", "smem")
        )
        b_is_smem_pinned = mma_b_tiers == ("smem",)
        a_is_dual_reg_smem = ("reg" in mma_a_tiers) and ("smem" in mma_a_tiers)
        assigned: dict[int, MemoryDomain] = {}
        for eid, e in list(self.edges.items()):
            src = self.nodes[e.src_op]
            dst = self.nodes[e.dst_op]
            if dst.op_kind == "wgmma" and e.operand_role == "rhs" and b_is_smem_pinned:
                # Hopper WGMMA ISA strictly pins operand B (rhs) in SMEM; Ampere mma.sync is Reg x Reg -> Reg
                dom: MemoryDomain = "smem_fixed"
                dm_kind: DualModeKind = "none"
            elif dst.op_kind == "wgmma" and (e.operand_role == "lhs" or e.relocatable) and a_is_dual_reg_smem:
                dom = "dual_mode"
                dm_kind = "wgmma_a_rs_or_ss"
            elif src.op_kind == "load":
                dom = "dual_mode"
                dm_kind = "copy_g2r_or_g2s"
            else:
                dom = "reg"
                dm_kind = "none"
            self.edges[eid] = replace(e, domain=dom, dual_mode_kind=dm_kind)
            assigned[eid] = dom

        # Populate default Stage 1 orbit freedoms if not explicitly set
        for op_id, n in list(self.nodes.items()):
            if n.orbit_freedoms:
                continue
            if n.op_kind == "load":
                freedoms: tuple[str, ...] = ("warp_perm", "reg_rename")
            elif n.op_kind in ("wgmma", "mma"):
                freedoms = ("contraction_k", "reg_rename")
            elif n.op_kind in ("elem", "cast", "reshape", "broadcast"):
                freedoms = ("elem_iso", "reg_rename")
            else:
                freedoms = ("reg_rename",)
            self.nodes[op_id] = replace(n, orbit_freedoms=freedoms)
        return assigned
