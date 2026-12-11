"""Backend A: Deterministic TileLang lowering driver via liblaypipe_tilelang.so.

NOTE: Intentionally omits `from __future__ import annotations` so TileLang's
`@T.prim_func` type-hint inspection resolves closure-captured shape variables.
"""

import json
import re
from dataclasses import dataclass
from typing import Any, Optional

import tilelang
import tilelang.language as T
import tvm
import tvm_ffi

from laypipe._ffi import load_tilelang_plugin
from laypipe.ir import JointPlan
from laypipe.schedule.verifier import detect_gpu_arch, get_hardware_spec


def _resolve_target_arch(target: Any) -> str:
    """Resolve concrete CUDA SM arch string (e.g. 'sm_90a', 'sm_80') from a TileLang/TVM target."""
    arch_str = ""
    if isinstance(target, tvm.target.Target):
        try:
            arch_str = str(target.arch) if getattr(target, "arch", None) else ""
        except Exception:
            arch_str = ""
        if not arch_str:
            m = re.search(r"sm_\d+a?", str(target))
            if m:
                arch_str = m.group(0)
    elif isinstance(target, dict):
        arch_str = str(target.get("arch", "") or "")
    elif isinstance(target, str):
        m = re.search(r"sm_\d+a?", target.lower())
        if m:
            arch_str = m.group(0)
    if not arch_str:
        arch_str = detect_gpu_arch()
    arch_low = arch_str.lower().strip()
    if arch_low == "sm_90":
        return "sm_90a"
    return arch_low


def extract_tilelang_dyn_smem_bytes(host_source: str, cuda_source: str) -> int:
    """Extract exact runtime dynamic shared memory size (bytes) from TileLang host/device source."""
    if "buf_dyn_shmem" not in cuda_source:
        return 0
    calls = re.findall(
        r"TVMFFIFunctionCall\([^,]+_kernel_packed,\s*\(TVMFFIAny\*\)\s*stack_ffi_any,\s*(\d+),",
        host_source,
    )
    if not calls:
        return 0
    n_args = int(calls[-1])
    vals = re.findall(
        rf"stack_ffi_any\)\[{n_args - 1}\]\.v_int64\)\s*=\s*\(\(int64_t\)(\d+)\)",
        host_source,
    )
    return int(vals[-1]) if vals else 0


@dataclass(frozen=True)
class LoweredTileLangArtifact:
    """Result of deterministic C++ pass injection + TileLang compilation."""

    plan_fingerprint: str
    variant: str
    tir_before: dict
    tir_after: dict
    kernel: Any
    cuda_source: str
    pass_configs: dict
    host_source: str = ""
    dyn_smem_bytes: int = 0


class TileLangBackendA:
    """Zero-intrusion deterministic Backend A driving clean upstream TileLang."""

    def __init__(self, target: Any = "cuda") -> None:
        load_tilelang_plugin()
        self.target = target
        self.arch = _resolve_target_arch(target)
        self.hw = get_hardware_spec(self.arch)
        self._extract_summary_fn = tvm_ffi.get_global_func(
            "laypipe.tilelang.extract_tir_summary"
        )
        self._apply_pass_fn = tvm_ffi.get_global_func(
            "laypipe.tilelang.apply_joint_plan_pass"
        )
        self._apply_full_pass_fn = tvm_ffi.get_global_func(
            "laypipe.tilelang.apply_full_joint_plan_pass"
        )
        self._apply_laypipe_pass_fn = tvm_ffi.get_global_func(
            "laypipe.tilelang.apply_laypipe_plan_pass"
        )
        self._apply_post_ws_pass_fn = tvm_ffi.get_global_func(
            "laypipe.tilelang.apply_post_ws_schedule_pass"
        )
        self._apply_filtration_shfl_fn = tvm_ffi.get_global_func(
            "laypipe.tilelang.apply_filtration_shfl_pass"
        )
        self._verify_swz_fn = tvm_ffi.get_global_func(
            "laypipe.tilelang.verify_swizzle_f2_equivalence"
        )

    def extract_tir_summary(self, func: tvm.tirx.PrimFunc) -> dict:
        raw = str(self._extract_summary_fn(func))
        return json.loads(raw)

    def verify_swizzle_equivalence(
        self, num_bits: int, b_bits: int, elem_bits: int
    ) -> dict:
        raw = str(self._verify_swz_fn(int(num_bits), int(b_bits), int(elem_bits)))
        return json.loads(raw)

    def apply_deterministic_pass(
        self,
        func: tvm.tirx.PrimFunc,
        *,
        buffer_swizzle_b: Optional[dict] = None,
        buffer_scope_overrides: Optional[dict] = None,
        pipeline_num_stages: int = -1,
        lock_linear_if_zero: bool = False,
        enable_gemm_duality: bool = True,
        enable_fast_subbyte_cast: bool = True,
        target_consumer_threads: int = -1,
        ws_producer_reg: int = 0,
        ws_consumer_reg: int = 0,
    ) -> tuple:
        """Apply liblaypipe_tilelang.so C++ PrimFuncPass before TileLang compilation."""
        tir_before = self.extract_tir_summary(func)
        swz_map = {str(k): int(v) for k, v in (buffer_swizzle_b or {}).items()}
        scope_map = {str(k): str(v) for k, v in (buffer_scope_overrides or {}).items()}
        sym = "main"
        if func.attrs and "global_symbol" in func.attrs:
            sym = str(func.attrs["global_symbol"])
        mod = tvm.IRModule({sym: func})
        pass_obj = self._apply_laypipe_pass_fn(
            swz_map,
            scope_map,
            int(pipeline_num_stages),
            bool(lock_linear_if_zero),
            bool(enable_gemm_duality),
            bool(enable_fast_subbyte_cast),
            int(target_consumer_threads),
            int(ws_producer_reg),
            int(ws_consumer_reg),
        )
        mod_after = pass_obj(mod)
        func_after = mod_after[sym]
        tir_after = self.extract_tir_summary(func_after)
        return func_after, tir_before, tir_after

    def apply_post_ws_schedule(
        self,
        func: tvm.tirx.PrimFunc,
        *,
        post_ws_schedule: str = "async_wg",
        fold_zero_fill: bool = True,
        bar0: int = 9,
        bar1: int = 10,
    ) -> tvm.tirx.PrimFunc:
        """Run upstream TileLang ProducerConsumerWarpSpecialized then LayPipe's generic C++
        Post-WS Async WGMMA / Inter-WG Ping-Pong pass (zero upstream TileLang edits).
        """
        if post_ws_schedule == "none" or not self.hw.supports_warp_specialization:
            return func
        sym = "main"
        if func.attrs and "global_symbol" in func.attrs:
            sym = str(func.attrs["global_symbol"])
        mod = tvm.IRModule({sym: func})
        target = tvm.target.Target(self.target)
        mod = tvm.tirx.transform.BindTarget(target)(mod)
        mod = tilelang.transform.MaterializeKernelLaunch(
            lower_thread_binding=True, default_threads=128
        )(mod)
        mod = tilelang.cuda.transform.AnnotateDeviceBoundTmaCopies()(mod)
        mod = tilelang.transform.AddWrapperForSingleBufStore()(mod)
        mod = tilelang.transform.LegalizeNegativeIndex()(mod)
        mod = tilelang.transform.InjectAssumes()(mod)
        mod = tilelang.transform.Simplify()(mod)
        mod = tilelang.cuda.transform.ProducerConsumerWarpSpecialized()(mod)

        enable_async = post_ws_schedule in ("async_wg", "pingpong_async")
        enable_pp = post_ws_schedule in ("pingpong", "pingpong_async")
        post_pass = self._apply_post_ws_pass_fn(
            bool(fold_zero_fill),
            bool(enable_async),
            bool(enable_pp),
            int(bar0),
            int(bar1),
        )
        mod = post_pass(mod)
        return mod[sym]

    def apply_filtration_shfl_pass(
        self,
        func: tvm.tirx.PrimFunc,
        buffer_shfl_masks: dict,
    ) -> tvm.tirx.PrimFunc:
        """Stage 4 Stop 1c Lowering: inject zero-SMEM `tl::shfl_xor_sync` butterflies into TIR."""
        if not buffer_shfl_masks:
            return func
        sym = "main"
        if func.attrs and "global_symbol" in func.attrs:
            sym = str(func.attrs["global_symbol"])
        clean_masks = {str(k): [int(m) for m in v] for k, v in buffer_shfl_masks.items() if v}
        if not clean_masks:
            return func
        mod = tvm.IRModule({sym: func})
        mod = self._apply_filtration_shfl_fn(clean_masks)(mod)
        return mod[sym]

    def compile_prim_func(
        self,
        func: tvm.tirx.PrimFunc,
        *,
        plan: JointPlan,
        variant: str,
        buffer_swizzle_b: Optional[dict] = None,
        buffer_scope_overrides: Optional[dict] = None,
        buffer_shfl_masks: Optional[dict] = None,
        pipeline_num_stages: Optional[int] = None,
        enable_gemm_duality: Optional[bool] = None,
        enable_fast_subbyte_cast: bool = True,
        ws_producer_reg: Optional[int] = None,
        ws_consumer_reg: Optional[int] = None,
        out_idx: Optional[list] = None,
        extra_pass_configs: Optional[dict] = None,
    ) -> LoweredTileLangArtifact:
        """Deterministically transform a PrimFunc via C++ pass and compile via upstream TileLang."""
        # On Hopper (WGMMA ISA: A in {Reg,SMEM}, B strictly SMEM-pinned), Reg-RHS is illegal so
        # Algebraic GEMM Duality defaults to True. On Ampere A100 (mma.sync ISA: Reg x Reg -> Reg),
        # DSL T.gemm(A_shared, B_frag, C) lowers directly to ldmatrix(A) + mma.sync(RR) without
        # transposing C, so dsl_gemm_allows_reg_rhs=True and Duality defaults to False.
        allows_reg_rhs = bool(
            getattr(self.hw, "dsl_gemm_allows_reg_rhs", self.hw.supports_mma_sr)
        )
        resolved_duality = (
            bool(enable_gemm_duality)
            if enable_gemm_duality is not None
            else (not allows_reg_rhs)
        )
        # Preserve num_stages=1 (enables 1-stage cp.async overlap on Ampere/Hopper without doubling
        # SMEM); only strip num_stages (0) when explicitly requested via pipeline_stages <= 0.
        stages_override = (
            int(pipeline_num_stages)
            if pipeline_num_stages is not None
            else (0 if plan.pipeline_stages <= 0 else int(plan.pipeline_stages))
        )
        # Map JointPlan WS topology -> consumer thread extent & setmaxnreg quotas generically.
        # On architectures without Hopper Warp Specialization (e.g. Ampere A100 sm_80),
        # disable WS / setmaxnreg / Post-WS WGMMA cleanly so all Ampere cp.async + mma.sync
        # pipelines and algebraic layout/scope passes lower safely without Hopper-only ops.
        use_ws = plan.topology.startswith("ws_") and self.hw.supports_warp_specialization
        target_consumer_threads = -1
        prod_reg = int(ws_producer_reg) if (use_ws and ws_producer_reg is not None) else 0
        cons_reg = int(ws_consumer_reg) if (use_ws and ws_consumer_reg is not None) else 0
        if use_ws:
            if plan.topology in ("ws_1p_1c", "ws_1cons"):
                target_consumer_threads = 128
            elif plan.topology in ("ws_1p_2c", "ws_2cons"):
                target_consumer_threads = 256
            elif plan.topology in ("ws_1p_3c", "ws_3cons"):
                target_consumer_threads = 384
            if prod_reg == 0 or cons_reg == 0:
                # Infer from JointPlan node_states reg_quota if explicitly specified
                p_regs = [
                    ns.reg_quota for ns in plan.node_states.values()
                    if ns.op_kind == "load" and ns.reg_quota is not None and 24 <= ns.reg_quota <= 240
                ]
                c_regs = [
                    ns.reg_quota for ns in plan.node_states.values()
                    if ns.op_kind != "load" and ns.reg_quota is not None and 24 <= ns.reg_quota <= 240
                ]
                if prod_reg == 0 and p_regs:
                    prod_reg = int(min(p_regs))
                if cons_reg == 0 and c_regs:
                    cons_reg = int(max(c_regs))

        func_after, tir_before, tir_after = self.apply_deterministic_pass(
            func,
            buffer_swizzle_b=buffer_swizzle_b,
            buffer_scope_overrides=buffer_scope_overrides,
            pipeline_num_stages=stages_override,
            lock_linear_if_zero=False,
            enable_gemm_duality=resolved_duality,
            enable_fast_subbyte_cast=enable_fast_subbyte_cast,
            target_consumer_threads=target_consumer_threads,
            ws_producer_reg=prod_reg,
            ws_consumer_reg=cons_reg,
        )

        if buffer_shfl_masks:
            func_after = self.apply_filtration_shfl_pass(func_after, buffer_shfl_masks)
            tir_after = self.extract_tir_summary(func_after)

        if use_ws and plan.post_ws_schedule != "none":
            func_after = self.apply_post_ws_schedule(
                func_after,
                post_ws_schedule=plan.post_ws_schedule,
            )
            tir_after = self.extract_tir_summary(func_after)

        # Deterministic pass configs: disable heuristic auto-WS unless JointPlan requests ws_*
        # on a Warp-Specialization-capable architecture (Hopper sm_90a+).
        pass_configs = {
            "tl.disable_warp_specialized": (not use_ws),
        }
        if extra_pass_configs:
            pass_configs.update(extra_pass_configs)

        kernel = tilelang.compile(
            func_after,
            out_idx=out_idx,
            target=self.target,
            pass_configs=pass_configs,
        )
        cuda_source = kernel.get_kernel_source()
        host_source = ""
        try:
            host_source = kernel.get_host_source()
        except Exception:
            host_source = ""
        dyn_smem = extract_tilelang_dyn_smem_bytes(host_source, cuda_source)
        return LoweredTileLangArtifact(
            plan_fingerprint=plan.fingerprint(),
            variant=variant,
            tir_before=tir_before,
            tir_after=tir_after,
            kernel=kernel,
            cuda_source=cuda_source,
            pass_configs=pass_configs,
            host_source=host_source,
            dyn_smem_bytes=dyn_smem,
        )

    def lower_from_joint_plan(
        self,
        func: tvm.tirx.PrimFunc,
        extracted_flow: Any,
        plan: JointPlan,
        *,
        enable_gemm_duality: Optional[bool] = None,
        enable_fast_subbyte_cast: bool = True,
        ws_producer_reg: Optional[int] = None,
        ws_consumer_reg: Optional[int] = None,
        out_idx: Optional[list] = None,
        extra_pass_configs: Optional[dict] = None,
    ) -> LoweredTileLangArtifact:
        """Generic zero-special-case lowering from ANY PrimFunc + ExtractedTileFlow + JointPlan.

        Automatically maps JointPlan's CarrierSpec decisions (swizzle B-bits, RS/SS buffer
        storage scopes for relocatable buffers, pipeline_stages, WS topology, setmaxnreg quotas,
        Algebraic GEMM Duality + chained SMEM bridge, and IEEE-754 FastSubByteCast) directly
        onto the TIR buffers via C++ ApplyLayPipePlanPass.
        """
        buf_swz: dict = {}
        buf_scopes: dict = {}
        buf_shfl: dict = {}
        reloc_set = set(extracted_flow.relocatable_buffers)

        for eid, cs in plan.carriers.items():
            bname = extracted_flow.edge_buffer_names.get(eid)
            if not bname:
                continue
            if bname in reloc_set and cs.storage_scope in ("local.fragment", "shared.dyn"):
                buf_scopes[bname] = cs.storage_scope
            if cs.storage_scope == "shared.dyn" and cs.common_swizzle[0] > 0:
                buf_swz[bname] = int(cs.common_swizzle[0])
            if cs.shfl_rounds > 0 and cs.shfl_bfly_masks:
                buf_scopes[bname] = "local.fragment"
                buf_shfl[bname] = [int(mask) for (_r, _l, mask) in cs.shfl_bfly_masks]

        return self.compile_prim_func(
            func,
            plan=plan,
            variant=plan.plan_tag or "generic_joint_plan",
            buffer_swizzle_b=buf_swz,
            buffer_scope_overrides=buf_scopes,
            buffer_shfl_masks=buf_shfl if buf_shfl else None,
            enable_gemm_duality=enable_gemm_duality,
            enable_fast_subbyte_cast=enable_fast_subbyte_cast,
            ws_producer_reg=ws_producer_reg,
            ws_consumer_reg=ws_consumer_reg,
            out_idx=out_idx,
            extra_pass_configs=extra_pass_configs,
        )

    def build_gated_gemm_prim_func(
        self,
        *,
        M: int,
        N: int,
        K: int,
        block_M: int = 128,
        block_N: int = 128,
        block_K: int = 64,
        threads: int = 256,
        variant: str = "Prop_G_SMEM",
        dtype: str = "bfloat16",
        accum_dtype: str = "float",
    ) -> tvm.tirx.PrimFunc:
        """Build Exp 1A / Exp 4 BF16 Gated GEMM Y = (X * G^T) @ W for any BPP variant.

        Variants:
          - Prop_G_SMEM: G stays [K, M] in HBM; transposed read absorbed at S2R via SMEM swizzle.
          - Prop_G_HBM:  G is prepacked to [M, K] in HBM; aligned row-major load.
          - Prop_X_HBM:  X is prepacked to [K, M] in HBM; fused in [K, M] + transpose_A GEMM.
          - StopAtLoad_DirectReg: G stays [K, M], read directly G2R with zero G SMEM buffer.
        """
        num_k_tiles = K // block_K

        if variant == "Prop_G_SMEM":

            @T.prim_func
            def gated_gemm_prop_g_smem(
                X: T.Tensor((M, K), dtype),
                G: T.Tensor((K, M), dtype),
                W: T.Tensor((K, N), dtype),
                Y: T.Tensor((M, N), dtype),
            ):
                with T.Kernel(
                    T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
                ) as (bx, by):
                    X_shared = T.alloc_shared((block_M, block_K), dtype)
                    G_shared = T.alloc_shared((block_K, block_M), dtype)
                    W_shared = T.alloc_shared((block_K, block_N), dtype)
                    A_gated = T.alloc_shared((block_M, block_K), dtype)
                    C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                    T.clear(C_local)
                    for ko in T.Pipelined(num_k_tiles, num_stages=3):
                        T.copy(X[by * block_M, ko * block_K], X_shared)
                        T.copy(G[ko * block_K, by * block_M], G_shared)
                        T.copy(W[ko * block_K, bx * block_N], W_shared)
                        for i, j in T.Parallel(block_M, block_K):
                            A_gated[i, j] = X_shared[i, j] * G_shared[j, i]
                        T.gemm(A_gated, W_shared, C_local)
                    T.copy(C_local, Y[by * block_M, bx * block_N])

            return gated_gemm_prop_g_smem

        if variant == "Prop_G_HBM":

            @T.prim_func
            def gated_gemm_prop_g_hbm(
                X: T.Tensor((M, K), dtype),
                G_packed: T.Tensor((M, K), dtype),
                W: T.Tensor((K, N), dtype),
                Y: T.Tensor((M, N), dtype),
            ):
                with T.Kernel(
                    T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
                ) as (bx, by):
                    X_shared = T.alloc_shared((block_M, block_K), dtype)
                    G_shared = T.alloc_shared((block_M, block_K), dtype)
                    W_shared = T.alloc_shared((block_K, block_N), dtype)
                    A_gated = T.alloc_shared((block_M, block_K), dtype)
                    C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                    T.clear(C_local)
                    for ko in T.Pipelined(num_k_tiles, num_stages=3):
                        T.copy(X[by * block_M, ko * block_K], X_shared)
                        T.copy(G_packed[by * block_M, ko * block_K], G_shared)
                        T.copy(W[ko * block_K, bx * block_N], W_shared)
                        for i, j in T.Parallel(block_M, block_K):
                            A_gated[i, j] = X_shared[i, j] * G_shared[i, j]
                        T.gemm(A_gated, W_shared, C_local)
                    T.copy(C_local, Y[by * block_M, bx * block_N])

            return gated_gemm_prop_g_hbm

        if variant == "Prop_X_HBM":

            @T.prim_func
            def gated_gemm_prop_x_hbm(
                X_packed: T.Tensor((K, M), dtype),
                G: T.Tensor((K, M), dtype),
                W: T.Tensor((K, N), dtype),
                Y: T.Tensor((M, N), dtype),
            ):
                with T.Kernel(
                    T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
                ) as (bx, by):
                    X_shared = T.alloc_shared((block_K, block_M), dtype)
                    G_shared = T.alloc_shared((block_K, block_M), dtype)
                    W_shared = T.alloc_shared((block_K, block_N), dtype)
                    A_t_gated = T.alloc_shared((block_K, block_M), dtype)
                    C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                    T.clear(C_local)
                    for ko in T.Pipelined(num_k_tiles, num_stages=3):
                        T.copy(X_packed[ko * block_K, by * block_M], X_shared)
                        T.copy(G[ko * block_K, by * block_M], G_shared)
                        T.copy(W[ko * block_K, bx * block_N], W_shared)
                        for j, i in T.Parallel(block_K, block_M):
                            A_t_gated[j, i] = X_shared[j, i] * G_shared[j, i]
                        T.gemm(A_t_gated, W_shared, C_local, transpose_A=True)
                    T.copy(C_local, Y[by * block_M, bx * block_N])

            return gated_gemm_prop_x_hbm

        if variant == "StopAtLoad_DirectReg":

            @T.prim_func
            def gated_gemm_direct_reg(
                X: T.Tensor((M, K), dtype),
                G: T.Tensor((K, M), dtype),
                W: T.Tensor((K, N), dtype),
                Y: T.Tensor((M, N), dtype),
            ):
                with T.Kernel(
                    T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads
                ) as (bx, by):
                    X_shared = T.alloc_shared((block_M, block_K), dtype)
                    W_shared = T.alloc_shared((block_K, block_N), dtype)
                    A_gated = T.alloc_shared((block_M, block_K), dtype)
                    C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                    T.clear(C_local)
                    for ko in T.Pipelined(num_k_tiles, num_stages=1):
                        T.copy(X[by * block_M, ko * block_K], X_shared)
                        T.copy(W[ko * block_K, bx * block_N], W_shared)
                        for i, j in T.Parallel(block_M, block_K):
                            A_gated[i, j] = (
                                X_shared[i, j] * G[ko * block_K + j, by * block_M + i]
                            )
                        T.gemm(A_gated, W_shared, C_local)
                    T.copy(C_local, Y[by * block_M, bx * block_N])

            return gated_gemm_direct_reg

        raise ValueError(f"Unsupported gated GEMM variant: {variant}")

    def compile_gated_gemm_from_plan(
        self,
        plan: JointPlan,
        *,
        M: int,
        N: int,
        K: int,
        variant: str,
        block_M: int = 128,
        block_N: int = 128,
        block_K: int = 64,
        dtype: str = "bfloat16",
        out_idx: Any = "default",
    ) -> LoweredTileLangArtifact:
        """Lower a verified JointPlan for Gated GEMM deterministically through C++ pass."""
        threads = plan.num_warps * 32
        func = self.build_gated_gemm_prim_func(
            M=M,
            N=N,
            K=K,
            block_M=block_M,
            block_N=block_N,
            block_K=block_K,
            threads=threads,
            variant=variant,
            dtype=dtype,
        )

        # Extract common_swizzle B-bits directly from JointPlan carriers (fallback 3 for 128B BF16)
        swz_b_g = 3
        for cs in plan.carriers.values():
            if cs.common_swizzle[0] > 0:
                swz_b_g = cs.common_swizzle[0]
                break

        buf_swz = {
            "X_shared": 3,
            "W_shared": 3,
        }
        if variant in ("Prop_G_SMEM", "Prop_G_HBM", "Prop_X_HBM"):
            buf_swz["G_shared"] = swz_b_g

        resolved_out_idx = [3] if out_idx == "default" else out_idx
        return self.compile_prim_func(
            func,
            plan=plan,
            variant=variant,
            buffer_swizzle_b=buf_swz,
            out_idx=resolved_out_idx,
        )

    def build_dual_gemm_rs_ss_prim_func(
        self,
        *,
        M: int,
        K: int,
        D: int,
        block_M: int = 64,
        block_N: int = 64,
        block_K: int = 64,
        threads: int = 128,
        p_storage: str = "RS",
        dtype: str = "float16",
        accum_dtype: str = "float",
    ) -> tvm.tirx.PrimFunc:
        """Build a Dual-GEMM Q @ K^T @ V kernel switching intermediate P between RS and SS."""
        num_kv_tiles = K // block_N

        if p_storage == "RS":

            @T.prim_func
            def dual_gemm_rs(
                Q: T.Tensor((M, D), dtype),
                K_mat: T.Tensor((K, D), dtype),
                V_mat: T.Tensor((K, D), dtype),
                O: T.Tensor((M, D), dtype),
            ):
                with T.Kernel(T.ceildiv(M, block_M), threads=threads) as bx:
                    Q_shared = T.alloc_shared((block_M, D), dtype)
                    K_shared = T.alloc_shared((block_N, D), dtype)
                    V_shared = T.alloc_shared((block_N, D), dtype)
                    S_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                    P_frag = T.alloc_fragment((block_M, block_N), dtype)
                    O_local = T.alloc_fragment((block_M, D), accum_dtype)
                    T.copy(Q[bx * block_M, 0], Q_shared)
                    T.clear(O_local)
                    for ko in T.Pipelined(num_kv_tiles, num_stages=2):
                        T.copy(K_mat[ko * block_N, 0], K_shared)
                        T.copy(V_mat[ko * block_N, 0], V_shared)
                        T.clear(S_local)
                        T.gemm(Q_shared, K_shared, S_local, transpose_B=True)
                        T.copy(S_local, P_frag)
                        T.gemm(P_frag, V_shared, O_local)
                    T.copy(O_local, O[bx * block_M, 0])

            return dual_gemm_rs

        if p_storage == "SS":

            @T.prim_func
            def dual_gemm_ss(
                Q: T.Tensor((M, D), dtype),
                K_mat: T.Tensor((K, D), dtype),
                V_mat: T.Tensor((K, D), dtype),
                O: T.Tensor((M, D), dtype),
            ):
                with T.Kernel(T.ceildiv(M, block_M), threads=threads) as bx:
                    Q_shared = T.alloc_shared((block_M, D), dtype)
                    K_shared = T.alloc_shared((block_N, D), dtype)
                    V_shared = T.alloc_shared((block_N, D), dtype)
                    S_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                    P_shared = T.alloc_shared((block_M, block_N), dtype)
                    O_local = T.alloc_fragment((block_M, D), accum_dtype)
                    T.copy(Q[bx * block_M, 0], Q_shared)
                    T.clear(O_local)
                    for ko in T.Pipelined(num_kv_tiles, num_stages=2):
                        T.copy(K_mat[ko * block_N, 0], K_shared)
                        T.copy(V_mat[ko * block_N, 0], V_shared)
                        T.clear(S_local)
                        T.gemm(Q_shared, K_shared, S_local, transpose_B=True)
                        T.copy(S_local, P_shared)
                        T.gemm(P_shared, V_shared, O_local)
                    T.copy(O_local, O[bx * block_M, 0])

            return dual_gemm_ss

        raise ValueError(f"Unsupported p_storage={p_storage}, expected 'RS' or 'SS'")
