"""Stage 0 Generic Triton Frontend Lifter: Triton TTIR / @triton.jit -> LayPipe TileFlowGraph + ELL.

Unifies Triton TTIR (`tt.load`, `tt.trans`, `tt.dot`, `tt.store`, `arith.*`, `tt.reduce`,
`scf.for`) into the EXACT same symmetric `TileFlowGraph`, `ExtendedLinearLayout`, and
Stage-0 Default Domains as TileLang TIR (`tir_extractor.py`).
"""

from __future__ import annotations

import ast
import inspect
import re
from typing import Any, Mapping

from laypipe.algebra import ExtendedLinearLayout, F2Matrix, HybridAddressMap, LinearLayout
from laypipe.ir.flow_graph import FlowEdge, FlowNode, TensorBoundaryAttr, TileFlowGraph
from laypipe.ir.tir_extractor import ExtractedTileFlow, _hbm_map_for_ell, _make_2d_ell

_DTYPE_BITS: dict[str, int] = {
    "i1": 1,
    "i4": 4,
    "i8": 8,
    "ui8": 8,
    "f8E4M3FN": 8,
    "f8E4M3FNUZ": 8,
    "f8E5M2": 8,
    "fp8": 8,
    "f16": 16,
    "bf16": 16,
    "i16": 16,
    "f32": 32,
    "i32": 32,
    "f64": 64,
    "i64": 64,
}

_RE_TTIR_TENSOR = re.compile(r"tensor<([0-9x]+)x([a-zA-Z0-9_]+)(?:,\s*[^>]+)?>")
_RE_SSA_DEF = re.compile(r"^\s*(%[a-zA-Z0-9_.$]+)\s*=\s*(.+)$")
_RE_SSA_USES = re.compile(r"%[a-zA-Z0-9_.$]+")
_RE_FUNC_NAME = re.compile(r"tt\.func\s+(?:public\s+)?@([a-zA-Z0-9_.$]+)")


def _parse_tensor_type(line: str) -> tuple[tuple[int, ...], int]:
    """Extract (shape, elem_bits) from a TTIR tensor type such as `tensor<128x64xbf16>`."""
    matches = _RE_TTIR_TENSOR.findall(line)
    if not matches:
        return (16, 16), 16
    dims_str, dtype_str = matches[-1]
    dims = tuple(int(d) for d in dims_str.split("x") if d.isdigit())
    elem_bits = _DTYPE_BITS.get(dtype_str, 16)
    return (dims if dims else (16, 16)), elem_bits


def _tile_bytes_from_shape(shape: tuple[int, ...], elem_bits: int) -> int:
    elems = 1
    for d in shape:
        elems *= max(1, int(d))
    return (elems * max(1, elem_bits) + 7) // 8


def extract_tile_flow_from_ttir(
    ttir_text: str,
    *,
    num_warps: int = 4,
    default_stages: int = 1,
    mutability_hints: Mapping[str, str] | None = None,
    reuse_hints: Mapping[str, int] | None = None,
    hw: Any = None,
) -> ExtractedTileFlow:
    """Parse real Triton MLIR TTIR text directly into LayPipe's TileFlowGraph + ELL."""
    m_fn = _RE_FUNC_NAME.search(ttir_text)
    func_name = m_fn.group(1) if m_fn else "triton_kernel"
    mut_hints = dict(mutability_hints or {})
    r_hints = dict(reuse_hints or {})
    supports_wgmma = bool(getattr(hw, "supports_wgmma", True)) if hw is not None else True
    supports_ldsm_t = bool(getattr(hw, "supports_ldsm_trans", True)) if hw is not None else True

    fg = TileFlowGraph(name=func_name)
    next_op_id = 0
    next_edge_id = 0

    # Track SSA value -> (producing op_id, op_kind, shape, elem_bits, is_transposed_view, buf_name)
    ssa_state: dict[str, dict[str, Any]] = {}
    edge_buffer_names: dict[int, str] = {}
    buf_to_edges: dict[str, list[int]] = {}
    relocatable_bufs: list[str] = []
    transposed_edges: list[int] = []
    loop_depth = 0
    brace_depth = 0
    loop_brace_stack: list[int] = []

    for raw_line in ttir_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue

        if "scf.for " in line:
            loop_depth += 1
            loop_brace_stack.append(brace_depth)

        in_loop = loop_depth > 0

        # Track tt.store (no LHS SSA assignment)
        if line.startswith("tt.store "):
            uses = _RE_SSA_USES.findall(line)
            shape, elem_bits = _parse_tensor_type(line)
            # In `tt.store %ptr, %val`, the value operand is the second SSA (or last tensor SSA)
            src_ssa = None
            for u in reversed(uses):
                if u in ssa_state:
                    src_ssa = u
                    break
            op_id = next_op_id
            next_op_id += 1
            out_name = f"store_{op_id}"
            st_ell_base = _make_2d_ell(shape, num_warps=num_warps, elem_bits=elem_bits)
            hbm_map = _hbm_map_for_ell(st_ell_base, {"elem_bits": elem_bits})
            st_ell = ExtendedLinearLayout(
                layout=st_ell_base.layout,
                packing=st_ell_base.packing,
                domain=st_ell_base.domain,
                hbm_map=hbm_map,
                swizzle_b=st_ell_base.swizzle_b,
                tile_shape=st_ell_base.tile_shape,
            )
            battr = TensorBoundaryAttr(
                mutability="output_abi",
                hbm_map=hbm_map,
                elem_bits=elem_bits,
                tile_shape=shape,
            )
            fg.add_node(
                FlowNode(
                    op_id=op_id,
                    name=out_name,
                    op_kind="store",
                    in_loop=in_loop,
                    loop_depth=loop_depth,
                    anchor_layout=st_ell.layout,
                    boundary_attr=battr,
                    ell=st_ell,
                )
            )
            if src_ssa is not None:
                st = ssa_state[src_ssa]
                eid = next_edge_id
                next_edge_id += 1
                bname = st["buf_name"]
                fg.add_edge(
                    FlowEdge(
                        edge_id=eid,
                        src_op=st["op_id"],
                        dst_op=op_id,
                        operand_role="out",
                        tile_bytes=_tile_bytes_from_shape(st["shape"], st["elem_bits"]),
                        elem_bits=st["elem_bits"],
                        relocatable=False,
                        in_loop=in_loop,
                        is_transposed=bool(st["is_transposed"]),
                    )
                )
                edge_buffer_names[eid] = bname
                buf_to_edges.setdefault(bname, []).append(eid)
                if st["is_transposed"]:
                    transposed_edges.append(eid)

        m_def = _RE_SSA_DEF.match(line)
        if m_def:
            lhs = m_def.group(1)
            rhs = m_def.group(2)
            shape, elem_bits = _parse_tensor_type(rhs)
            uses = [u for u in _RE_SSA_USES.findall(rhs) if u in ssa_state]

            # 1. tt.load -> Stage-0 Load node with natural HBM stride=1 anchor
            if rhs.startswith("tt.load "):
                op_id = next_op_id
                next_op_id += 1
                load_name = f"load_{lhs.lstrip('%')}"
                mut = mut_hints.get(load_name, mut_hints.get(lhs, "dynamic_act"))
                if mut not in ("static_weight", "dynamic_act", "output_abi"):
                    mut = "dynamic_act"
                reuse_r = int(r_hints.get(load_name, 1024 if mut == "static_weight" else 1))
                ld_ell_base = _make_2d_ell(shape, num_warps=num_warps, elem_bits=elem_bits)
                hbm_map = _hbm_map_for_ell(ld_ell_base, {"elem_bits": elem_bits})
                ld_ell = ExtendedLinearLayout(
                    layout=ld_ell_base.layout,
                    packing=ld_ell_base.packing,
                    domain=ld_ell_base.domain,
                    hbm_map=hbm_map,
                    swizzle_b=ld_ell_base.swizzle_b,
                    tile_shape=ld_ell_base.tile_shape,
                )
                battr = TensorBoundaryAttr(
                    mutability=mut,  # type: ignore[arg-type]
                    hbm_map=hbm_map,
                    elem_bits=elem_bits,
                    reuse_count_r=reuse_r,
                    tile_shape=shape,
                )
                fg.add_node(
                    FlowNode(
                        op_id=op_id,
                        name=load_name,
                        op_kind="load",
                        in_loop=in_loop,
                        loop_depth=loop_depth,
                        anchor_layout=ld_ell.layout,
                        boundary_attr=battr,
                        ell=ld_ell,
                    )
                )
                ssa_state[lhs] = {
                    "op_id": op_id,
                    "op_kind": "load",
                    "shape": shape,
                    "elem_bits": elem_bits,
                    "is_transposed": False,
                    "buf_name": load_name,
                }

            # 2. tt.trans -> unified F2 transpose view (exact same representation as TileLang [j,i]!)
            elif rhs.startswith("tt.trans ") and uses:
                src_st = ssa_state[uses[0]]
                t_shape = (
                    (src_st["shape"][1], src_st["shape"][0], *src_st["shape"][2:])
                    if len(src_st["shape"]) >= 2
                    else shape
                )
                ssa_state[lhs] = {
                    "op_id": src_st["op_id"],
                    "op_kind": src_st["op_kind"],
                    "shape": t_shape,
                    "elem_bits": src_st["elem_bits"],
                    "is_transposed": not bool(src_st["is_transposed"]),
                    "buf_name": src_st["buf_name"],
                }

            # 3. tt.dot -> wgmma (Hopper) or mma (Ampere) with contraction_dim="k"
            elif rhs.startswith("tt.dot ") and len(uses) >= 2:
                op_id = next_op_id
                next_op_id += 1
                dot_kind = "wgmma" if supports_wgmma else "mma"
                dot_name = f"dot_{op_id}"
                dot_ell = _make_2d_ell(shape, num_warps=num_warps, elem_bits=elem_bits)
                fg.add_node(
                    FlowNode(
                        op_id=op_id,
                        name=dot_name,
                        op_kind=dot_kind,  # type: ignore[arg-type]
                        in_loop=in_loop,
                        loop_depth=loop_depth,
                        anchor_layout=dot_ell.layout,
                        contraction_dim="k",
                        ell=dot_ell,
                    )
                )
                for idx_u, u in enumerate(uses[:2]):
                    st = ssa_state[u]
                    role = "lhs" if idx_u == 0 else "rhs"
                    is_reloc = st["op_kind"] in ("elem", "cast", "reduce", "lop3_dequant") and role == "lhs"
                    bname = st["buf_name"]
                    if is_reloc and bname not in relocatable_bufs:
                        relocatable_bufs.append(bname)
                    eid = next_edge_id
                    next_edge_id += 1
                    fg.add_edge(
                        FlowEdge(
                            edge_id=eid,
                            src_op=st["op_id"],
                            dst_op=op_id,
                            operand_role=role,
                            tile_bytes=_tile_bytes_from_shape(st["shape"], st["elem_bits"]),
                            elem_bits=st["elem_bits"],
                            relocatable=is_reloc,
                            in_loop=in_loop,
                            is_transposed=bool(st["is_transposed"]),
                        )
                    )
                    edge_buffer_names[eid] = bname
                    buf_to_edges.setdefault(bname, []).append(eid)
                    if st["is_transposed"]:
                        transposed_edges.append(eid)
                ssa_state[lhs] = {
                    "op_id": op_id,
                    "op_kind": dot_kind,
                    "shape": shape,
                    "elem_bits": elem_bits,
                    "is_transposed": False,
                    "buf_name": dot_name,
                }

            # 4. Elementwise / Cast / Reduce / Broadcast / Reshape
            elif uses and any(
                rhs.startswith(pfx)
                for pfx in (
                    "arith.",
                    "math.",
                    "tt.fp_to_fp",
                    "tt.reduce",
                    "tt.broadcast",
                    "tt.expand_dims",
                    "tt.reshape",
                )
            ):
                if rhs.startswith("tt.reduce"):
                    okind = "reduce"
                elif rhs.startswith(("arith.extf", "arith.truncf", "arith.sitofp", "arith.uitofp", "tt.fp_to_fp")):
                    src_bits = min(ssa_state[u]["elem_bits"] for u in uses)
                    okind = "lop3_dequant" if (src_bits <= 8 and elem_bits >= 16) else "cast"
                elif rhs.startswith(("tt.broadcast", "tt.expand_dims")):
                    okind = "broadcast"
                elif rhs.startswith("tt.reshape"):
                    okind = "reshape"
                else:
                    okind = "elem"

                # Keep pure scalar/pointer arithmetic out of tile graph unless tensor inputs exist
                any_trans = any(bool(ssa_state[u]["is_transposed"]) for u in uses)
                first_bits = ssa_state[uses[0]]["elem_bits"]
                allow_ldsm = any_trans and first_bits == 16 and supports_ldsm_t

                # Mark transposed producer's anchor_layout & ELL as transposed relative to consumer
                for u in uses:
                    st = ssa_state[u]
                    if st["is_transposed"]:
                        pnode = fg.nodes[st["op_id"]]
                        p_ell = pnode.ell.with_transpose() if pnode.ell is not None else _make_2d_ell(
                            st["shape"], num_warps=num_warps, elem_bits=st["elem_bits"], transposed=True
                        )
                        fg.nodes[st["op_id"]] = FlowNode(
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
                node_name = f"{okind}_{lhs.lstrip('%')}"
                op_ell = _make_2d_ell(shape, num_warps=num_warps, elem_bits=elem_bits)
                fg.add_node(
                    FlowNode(
                        op_id=op_id,
                        name=node_name,
                        op_kind=okind,  # type: ignore[arg-type]
                        in_loop=in_loop,
                        loop_depth=loop_depth,
                        anchor_layout=op_ell.layout,
                        allow_ldsm_trans=allow_ldsm,
                        ell=op_ell,
                    )
                )
                for u in uses:
                    st = ssa_state[u]
                    eid = next_edge_id
                    next_edge_id += 1
                    bname = st["buf_name"]
                    role = "gate" if st["is_transposed"] else "data"
                    fg.add_edge(
                        FlowEdge(
                            edge_id=eid,
                            src_op=st["op_id"],
                            dst_op=op_id,
                            operand_role=role,
                            tile_bytes=_tile_bytes_from_shape(st["shape"], st["elem_bits"]),
                            elem_bits=st["elem_bits"],
                            relocatable=False,
                            in_loop=in_loop,
                            is_transposed=bool(st["is_transposed"]),
                        )
                    )
                    edge_buffer_names[eid] = bname
                    buf_to_edges.setdefault(bname, []).append(eid)
                    if st["is_transposed"]:
                        transposed_edges.append(eid)
                ssa_state[lhs] = {
                    "op_id": op_id,
                    "op_kind": okind,
                    "shape": shape,
                    "elem_bits": elem_bits,
                    "is_transposed": False,
                    "buf_name": node_name,
                }

        # Update brace depth & scf.for exit
        brace_depth += line.count("{") - line.count("}")
        while loop_brace_stack and brace_depth <= loop_brace_stack[-1]:
            loop_brace_stack.pop()
            loop_depth = max(0, loop_depth - 1)

    fanout_buffers = tuple(
        sorted(
            bname
            for bname, eids in buf_to_edges.items()
            if len(eids) >= 2
        )
    )
    # Apply Stage-0 hardware-aware Default Domain Initialization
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
        raw_tir_flow={"frontend": "triton_ttir", "func_name": func_name},
    )


def extract_tile_flow_from_triton(
    kernel_or_ttir: Any,
    *,
    signature: Mapping[str, str] | None = None,
    constants: Mapping[str, Any] | None = None,
    num_warps: int = 4,
    num_stages: int = 1,
    mutability_hints: Mapping[str, str] | None = None,
    reuse_hints: Mapping[str, int] | None = None,
    hw: Any = None,
) -> ExtractedTileFlow:
    """Lift a Triton kernel (live `@triton.jit` compiled to TTIR, or raw TTIR string) to TileFlowGraph.

    When `kernel_or_ttir` is a raw TTIR string, parses it directly.
    When it is a `@triton.jit` function and `signature` is provided, invokes Triton's own
    frontend to emit exact MLIR TTIR (`compiled.asm["ttir"]`) and parses that TTIR.
    Otherwise falls back to Python AST inspection of `tl.load / tl.trans / tl.dot / tl.store`.
    """
    if isinstance(kernel_or_ttir, str):
        return extract_tile_flow_from_ttir(
            kernel_or_ttir,
            num_warps=num_warps,
            default_stages=num_stages,
            mutability_hints=mutability_hints,
            reuse_hints=reuse_hints,
            hw=hw,
        )

    # Path A: Live Triton TTIR dump when signature is supplied
    if signature is not None:
        try:
            import triton
            from triton.compiler import ASTSource

            src = ASTSource(fn=kernel_or_ttir, signature=dict(signature), constexprs=dict(constants or {}))
            compiled = triton.compile(src, options={"num_warps": num_warps, "num_stages": num_stages})
            ttir_str = compiled.asm.get("ttir", "")
            if ttir_str:
                return extract_tile_flow_from_ttir(
                    ttir_str,
                    num_warps=num_warps,
                    default_stages=num_stages,
                    mutability_hints=mutability_hints,
                    reuse_hints=reuse_hints,
                    hw=hw,
                )
        except Exception:
            pass

    # Path B: Pure Python AST extraction of `@triton.jit` source (`tl.load`, `tl.trans`, `tl.dot`, `tl.store`)
    fn_obj = getattr(kernel_or_ttir, "fn", kernel_or_ttir)
    src_code = inspect.getsource(fn_obj)
    tree = ast.parse(src_code)
    synth_lines = [f"tt.func public @{getattr(fn_obj, '__name__', 'triton_fn')}() {{"]
    in_for = False
    consts = dict(constants or {})
    bm = int(consts.get("BLOCK_M", consts.get("BM", 128)))
    bn = int(consts.get("BLOCK_N", consts.get("BN", 128)))
    bk = int(consts.get("BLOCK_K", consts.get("BK", 64)))
    dtype_tag = "bf16"

    def _call_name(call: ast.Call) -> str:
        if isinstance(call.func, ast.Attribute):
            return call.func.attr
        if isinstance(call.func, ast.Name):
            return call.func.id
        return ""

    def _walk_stmts(stmts: list[ast.stmt]) -> None:
        nonlocal in_for
        for st in stmts:
            if isinstance(st, ast.For):
                synth_lines.append("  scf.for %k = %c0 to %cK step %c1 {")
                prev = in_for
                in_for = True
                _walk_stmts(st.body)
                in_for = prev
                synth_lines.append("  }")
            elif isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                var = f"%{st.targets[0].id}"
                val = st.value
                if isinstance(val, ast.Call):
                    cname = _call_name(val)
                    if cname == "load":
                        synth_lines.append(f"    {var} = tt.load %ptr : tensor<{bm}x{bk}x{dtype_tag}>")
                    elif cname == "trans" and val.args and isinstance(val.args[0], ast.Name):
                        arg0 = f"%{val.args[0].id}"
                        synth_lines.append(f"    {var} = tt.trans {arg0} : tensor<{bk}x{bm}x{dtype_tag}>")
                    elif cname == "dot" and len(val.args) >= 2:
                        a0 = f"%{val.args[0].id}" if isinstance(val.args[0], ast.Name) else "%a"
                        a1 = f"%{val.args[1].id}" if isinstance(val.args[1], ast.Name) else "%b"
                        synth_lines.append(f"    {var} = tt.dot {a0}, {a1} : tensor<{bm}x{bn}xf32>")
                    elif cname in ("to", "cast") and isinstance(val.func, ast.Attribute) and isinstance(val.func.value, ast.Name):
                        arg0 = f"%{val.func.value.id}"
                        synth_lines.append(f"    {var} = arith.extf {arg0} : tensor<{bm}x{bk}x{dtype_tag}>")
                elif isinstance(val, ast.BinOp):
                    names = [f"%{n.id}" for n in ast.walk(val) if isinstance(n, ast.Name)]
                    if names:
                        synth_lines.append(
                            f"    {var} = arith.mulf {', '.join(names[:2])} : tensor<{bm}x{bk}x{dtype_tag}>"
                        )
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                cname = _call_name(st.value)
                if cname == "store" and len(st.value.args) >= 2 and isinstance(st.value.args[1], ast.Name):
                    vname = f"%{st.value.args[1].id}"
                    synth_lines.append(f"    tt.store %out_ptr, {vname} : tensor<{bm}x{bn}x{dtype_tag}>")

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            _walk_stmts(node.body)
    synth_lines.append("}")
    return extract_tile_flow_from_ttir(
        "\n".join(synth_lines),
        num_warps=num_warps,
        default_stages=num_stages,
        mutability_hints=mutability_hints,
        reuse_hints=reuse_hints,
        hw=hw,
    )
