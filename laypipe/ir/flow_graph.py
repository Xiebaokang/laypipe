"""Symmetric TileFlowGraph IR shared across BPP, Schedule Constructor, and Tuner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from laypipe.algebra import HybridAddressMap, LinearLayout

MutabilityKind = Literal["static_weight", "dynamic_act", "output_abi"]
OpKind = Literal[
    "load",
    "wgmma",
    "mma",
    "lop3_dequant",
    "elem",
    "cast",
    "reshape",
    "broadcast",
    "reduce",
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
