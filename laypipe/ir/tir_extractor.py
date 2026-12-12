"""Generic automatic frontend lifter: arbitrary TileLang PrimFunc -> LayPipe TileFlowGraph."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

import tvm_ffi

from laypipe._ffi import load_tilelang_plugin
from laypipe.algebra import ExtendedLinearLayout, F2Matrix, HybridAddressMap, LinearLayout
from laypipe.ir.flow_graph import FlowEdge, FlowNode, TensorBoundaryAttr, TileFlowGraph


@dataclass(frozen=True, slots=True)
class ExtractedTileFlow:
    """Result of lifting an arbitrary TileLang PrimFunc into symmetric JointIR."""

    graph: TileFlowGraph
    edge_buffer_names: dict[int, str]
    buffer_to_edge_ids: dict[str, tuple[int, ...]]
    relocatable_buffers: tuple[str, ...]
    transposed_edges: tuple[int, ...]
    fanout_buffers: tuple[str, ...]
    num_warps: int
    default_stages: int
    raw_tir_flow: dict[str, Any]


def _make_2d_ell(
    tile_shape: tuple[int, ...],
    *,
    num_warps: int = 4,
    elem_bits: int = 16,
    transposed: bool = False,
    hbm_map: HybridAddressMap | None = None,
) -> ExtendedLinearLayout:
    """Construct Stage-0 unified ELL carrying real tile dimensions, warps, and bit packing."""
    if len(tile_shape) >= 2:
        t2d = (int(tile_shape[-2]), int(tile_shape[-1]))
    elif len(tile_shape) == 1:
        t2d = (1, int(tile_shape[0]))
    else:
        t2d = (16, 16)
    return ExtendedLinearLayout.from_tile_2d(
        t2d,
        num_warps=max(1, num_warps),
        elem_bits=max(1, elem_bits),
        transposed=transposed,
        domain="reg",
        hbm_map=hbm_map,
    )


def _hbm_map_for_ell(
    ell: ExtendedLinearLayout,
    binfo: dict[str, Any] | None = None,
) -> HybridAddressMap:
    """Construct a tile-matched HybridAddressMap aligned 1-to-1 with `ell.layout.out_dims`."""
    out_dims = dict(ell.layout.out_dims)
    elem_bits = int(binfo.get("elem_bits", ell.elem_bits)) if binfo else ell.elem_bits
    dim_items = list(out_dims.items())
    if len(dim_items) >= 2:
        # `ExtendedLinearLayout.from_tile_2d` orders out_dims as {"d1": c_bits, "d0": r_bits}
        # with d1 as innermost stride-1 contiguous dim and d0 as outer row dim.
        inner_bits = dim_items[0][1]
        default_outer_stride = 1 << inner_bits
        strides = [int(s) for s in (binfo or {}).get("strides", []) if int(s) > 0]
        if len(strides) >= 2:
            s0, s1 = strides[-2], strides[-1]
            s0_is_pow2 = s0 > 0 and (s0 & (s0 - 1)) == 0
            s1_is_pow2 = s1 > 0 and (s1 & (s1 - 1)) == 0
            if s0_is_pow2 and s1_is_pow2 and s1 == 1:
                return HybridAddressMap.from_strides(out_dims, (1, default_outer_stride), elem_bits=elem_bits)
            return HybridAddressMap.from_strides(out_dims, (s1, s0), elem_bits=elem_bits)
        return HybridAddressMap.from_strides(out_dims, (1, default_outer_stride), elem_bits=elem_bits)
    return HybridAddressMap.from_strides(out_dims, (1,) * len(dim_items), elem_bits=elem_bits)


def extract_tile_flow_from_prim_func(
    prim_func: Any,
    *,
    mutability_hints: Mapping[str, str] | None = None,
    reuse_hints: Mapping[str, int] | None = None,
    hw: Any = None,
) -> ExtractedTileFlow:
    """Automatically lift ANY TileLang PrimFunc into LayPipe's symmetric TileFlowGraph.

    Zero operator-specific heuristics:
      - Discovers load / wgmma / elem / cast / reduce / store ops directly from TIR AST;
      - Builds buffer def-use dataflow edges with exact tile_bytes and elem_bits;
      - Automatically marks compute->compute/wgmma on-chip buffers as `relocatable=True`;
      - Automatically detects transposed BufferLoad indices and fan-out multi-consumers;
      - Respects optional boundary mutability hints (`static_weight` vs default `dynamic_act`).
    """
    load_tilelang_plugin()
    fn = tvm_ffi.get_global_func("laypipe.tilelang.extract_flow_graph_json")
    raw = json.loads(str(fn(prim_func)))

    buffers: dict[str, dict[str, Any]] = raw["buffers"]
    raw_ops: list[dict[str, Any]] = raw["ops"]
    func_name = str(raw.get("func_name", "main"))
    launch_threads = max(32, int(raw.get("launch_threads", 128)))
    num_warps = max(1, launch_threads // 32)
    default_stages = max(1, int(raw.get("default_stages", 1)))

    mut_hints = dict(mutability_hints or {})
    r_hints = dict(reuse_hints or {})

    fg = TileFlowGraph(name=func_name)
    next_op_id = 0
    next_edge_id = 0

    # Map TIR op index -> FlowNode op_id, and buffer name -> latest producing FlowNode op_id
    buf_producer: dict[str, tuple[int, str]] = {}  # buf_name -> (op_id, op_kind)
    direct_global_load_op: dict[str, int] = {}
    edge_buffer_names: dict[int, str] = {}
    buf_to_edges: dict[str, list[int]] = {}
    relocatable_bufs: list[str] = []
    transposed_edges: list[int] = []

    def _add_load_node_for_global(
        gname: str,
        *,
        in_loop: bool,
        loop_depth: int,
        tile_shape: tuple[int, ...] = (),
    ) -> int:
        nonlocal next_op_id
        binfo = buffers.get(gname, {"elem_bits": 16, "shape": [], "strides": [16, 1], "bytes": 0})
        mut = mut_hints.get(gname, "dynamic_act")
        if mut not in ("static_weight", "dynamic_act", "output_abi"):
            mut = "dynamic_act"
        reuse_r = int(r_hints.get(gname, 1024 if mut == "static_weight" else 1))
        full_shape = tuple(int(d) for d in binfo.get("shape", []) if int(d) > 0)
        elem_bits = int(binfo.get("elem_bits", 16))
        ell_base = _make_2d_ell(
            tile_shape,
            num_warps=num_warps,
            elem_bits=elem_bits,
            transposed=False,
        )
        hbm_map = _hbm_map_for_ell(ell_base, binfo)
        ell_load = ExtendedLinearLayout(
            layout=ell_base.layout,
            packing=ell_base.packing,
            domain=ell_base.domain,
            hbm_map=hbm_map,
            swizzle_b=ell_base.swizzle_b,
            tile_shape=ell_base.tile_shape,
        )
        battr = TensorBoundaryAttr(
            mutability=mut,  # type: ignore[arg-type]
            hbm_map=hbm_map,
            elem_bits=elem_bits,
            reuse_count_r=reuse_r,
            tile_shape=tile_shape,
            full_shape=full_shape,
        )
        op_id = next_op_id
        next_op_id += 1
        fg.add_node(
            FlowNode(
                op_id=op_id,
                name=gname,
                op_kind="load",
                in_loop=in_loop,
                loop_depth=max(1, loop_depth) if in_loop else 0,
                anchor_layout=ell_load.layout,
                boundary_attr=battr,
                ell=ell_load,
            )
        )
        return op_id

    for rop in raw_ops:
        kind = str(rop["op_kind"])
        in_loop = bool(rop["in_loop"])
        loop_depth = int(rop["loop_depth"])
        inputs = rop["inputs"]
        outputs = rop["outputs"]

        if kind == "load" and inputs and outputs:
            gname = str(inputs[0]["buffer"])
            dst_buf = str(outputs[0])
            dst_info = buffers.get(dst_buf, {})
            tshape = tuple(int(d) for d in dst_info.get("shape", []) if int(d) > 0)
            op_id = _add_load_node_for_global(
                gname, in_loop=in_loop, loop_depth=loop_depth, tile_shape=tshape
            )
            buf_producer[dst_buf] = (op_id, "load")
            continue

        # Only parallel-loop reversed indexing creates a layout conflict; WGMMA hardware
        # descriptors natively absorb transpose_A/transpose_B without a software layout conflict.
        transposed_bufs_in_op = {
            str(inp["buffer"])
            for inp in inputs
            if bool(inp.get("is_transposed", False)) and kind != "wgmma"
        }
        any_transposed = len(transposed_bufs_in_op) > 0
        out_name = str(outputs[0]) if outputs else str(rop["name"])
        out_info = buffers.get(out_name, {"elem_bits": 16, "shape": [], "strides": [16, 1]})

        out_shape = tuple(int(d) for d in out_info.get("shape", []) if int(d) > 0)
        out_elem_bits = int(out_info.get("elem_bits", 16))
        node_ell_base = _make_2d_ell(
            out_shape,
            num_warps=num_warps,
            elem_bits=out_elem_bits,
            transposed=False,
        )
        battr_node = None
        node_hbm: HybridAddressMap | None = None
        if kind == "store":
            node_hbm = _hbm_map_for_ell(node_ell_base, out_info)
            battr_node = TensorBoundaryAttr(
                mutability="output_abi",
                hbm_map=node_hbm,
                elem_bits=out_elem_bits,
                tile_shape=out_shape,
            )
        node_ell = ExtendedLinearLayout(
            layout=node_ell_base.layout,
            packing=node_ell_base.packing,
            domain=node_ell_base.domain,
            hbm_map=node_hbm,
            swizzle_b=node_ell_base.swizzle_b,
            tile_shape=node_ell_base.tile_shape,
        )

        # Allow LDSM.T automatically on 16-bit BF16/FP16 transposed reads when target supports LDSM.T
        first_in_bits = int(
            buffers.get(str(inputs[0]["buffer"]), {}).get("elem_bits", 16)
        ) if inputs else 16
        supports_ldsm_t = bool(getattr(hw, "supports_ldsm_trans", True)) if hw is not None else True
        allow_ldsm_t = any_transposed and (first_in_bits == 16) and supports_ldsm_t

        # Mark ONLY the specific transposed input producer's layout as transposed relative
        # to this consumer's canonical (i, j) real-tile ELL layout (so aligned sibling inputs have 0 conflict!).
        for tb in transposed_bufs_in_op:
            if tb in buf_producer:
                prod_id, _ = buf_producer[tb]
                pnode = fg.nodes[prod_id]
                p_ell = pnode.ell.with_transpose() if pnode.ell is not None else _make_2d_ell(
                    out_shape, num_warps=num_warps, elem_bits=first_in_bits, transposed=True
                )
                fg.nodes[prod_id] = FlowNode(
                    op_id=pnode.op_id,
                    name=pnode.name,
                    op_kind=pnode.op_kind,
                    in_loop=pnode.in_loop,
                    loop_depth=pnode.loop_depth,
                    anchor_layout=p_ell.layout,
                    boundary_attr=pnode.boundary_attr,
                    allow_ldsm_trans=pnode.allow_ldsm_trans,
                    contraction_dim=pnode.contraction_dim,
                    free_dims=pnode.free_dims,
                    s2r_layout=pnode.s2r_layout,
                    ldmatrix_layout=pnode.ldmatrix_layout,
                    permuted_store_layout=pnode.permuted_store_layout,
                    ell=p_ell,
                )

        op_id = next_op_id
        next_op_id += 1
        fg.add_node(
            FlowNode(
                op_id=op_id,
                name=str(rop["name"]),
                op_kind=kind,  # type: ignore[arg-type]
                in_loop=in_loop,
                loop_depth=max(1, loop_depth) if in_loop else 0,
                anchor_layout=node_ell.layout,
                boundary_attr=battr_node,
                allow_ldsm_trans=allow_ldsm_t,
                contraction_dim="k" if kind in ("wgmma", "mma") else None,
                ell=node_ell,
            )
        )

        # Wire def-use incoming edges
        for inp in inputs:
            bname = str(inp["buffer"])
            binfo = buffers.get(bname, {"elem_bits": 16, "bytes": 0, "scope": "local.fragment"})
            is_trans = bool(inp.get("is_transposed", False)) and kind != "wgmma"
            role = str(inp.get("role", "data"))
            if is_trans and role == "data":
                role = "gate"

            if bname in buf_producer:
                src_op_id, src_kind = buf_producer[bname]
                # Generic Relocatable rule (Hopper hardware contract):
                # WGMMA/MMA accumulator outputs MUST remain in registers (`local.fragment`),
                # whereas on-chip intermediate buffers produced by elem/cast/reduce/dequant
                # and consumed by a downstream WGMMA/MMA operand can legally relocate RS <-> SS,
                # and direct GMEM->local.fragment loads feeding WGMMA/MMA can legally promote
                # RS -> SS (`shared.dyn`) to unlock Hopper TMA + RingSMEM + Warp Specialization!
                is_reloc = (
                    (
                        src_kind in ("elem", "cast", "reduce", "lop3_dequant", "fp4_dequant")
                        or (src_kind == "load" and binfo.get("scope") == "local.fragment")
                    )
                    and kind in ("wgmma", "mma")
                )
                if is_reloc and bname not in relocatable_bufs:
                    relocatable_bufs.append(bname)
            elif binfo.get("scope") == "global" or bool(inp.get("direct_global", False)):
                # Implicit direct global read inside compute loop (e.g., G2R StopAtLoad / zero-SMEM Scale)
                if bname not in direct_global_load_op:
                    direct_global_load_op[bname] = _add_load_node_for_global(
                        bname, in_loop=in_loop, loop_depth=loop_depth, tile_shape=out_shape
                    )
                src_op_id = direct_global_load_op[bname]
                is_reloc = False
            else:
                continue

            eid = next_edge_id
            next_edge_id += 1
            tbytes = int(binfo.get("bytes", 0))
            if binfo.get("scope") == "global":
                # Estimate per-tile bytes from output tile shape if global read directly
                tbytes = int(out_info.get("bytes", 0))
            src_in_loop = fg.nodes[src_op_id].in_loop if src_op_id in fg.nodes else in_loop
            edge_in_loop = bool(in_loop and src_in_loop)
            fg.add_edge(
                FlowEdge(
                    edge_id=eid,
                    src_op=src_op_id,
                    dst_op=op_id,
                    operand_role=role,
                    tile_bytes=tbytes,
                    elem_bits=int(binfo.get("elem_bits", 16)),
                    relocatable=is_reloc,
                    in_loop=edge_in_loop,
                    is_transposed=is_trans,
                )
            )
            edge_buffer_names[eid] = bname
            buf_to_edges.setdefault(bname, []).append(eid)
            if is_trans:
                transposed_edges.append(eid)

        for out_b in outputs:
            ob_name = str(out_b)
            if buffers.get(ob_name, {}).get("scope") != "global":
                buf_producer[ob_name] = (op_id, kind)

    fanout_buffers = tuple(
        sorted(
            bname
            for bname, eids in buf_to_edges.items()
            if len(eids) >= 2
            and bname in buf_producer
            and buffers.get(bname, {}).get("scope", "").startswith("shared")
        )
    )

    # Stage 0: Apply hardware-aware Default Memory Domain Initialization
    fg.initialize_default_domains(hw=hw)

    return ExtractedTileFlow(
        graph=fg,
        edge_buffer_names=edge_buffer_names,
        buffer_to_edge_ids={k: tuple(v) for k, v in buf_to_edges.items()},
        relocatable_buffers=tuple(relocatable_bufs),
        transposed_edges=tuple(transposed_edges),
        fanout_buffers=fanout_buffers,
        num_warps=num_warps,
        default_stages=default_stages,
        raw_tir_flow=raw,
    )
