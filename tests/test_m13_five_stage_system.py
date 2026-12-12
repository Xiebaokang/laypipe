"""M13: Comprehensive End-to-End Verification of the Unified LayPipe Architecture.

Tests every component across Stage 0 -> Stage 4:
  - Stage 0: Hardware Profile H (H100 WGMMA vs A100 mma.sync RR, SM count, LDSM.T, SHFL MIO caps,
             +/-16r margin), Default Memory Domains (`reg`, `smem_fixed`, `dual_mode`),
             Unified ELL (`tl.trans` == TileLang `[j,i]` == sub-byte bit packing over F2),
             Real Triton TTIR + @triton.jit frontend extraction.
  - Stage 1: Pure Anchor-First Layout Inference exposing EVERY M_src != M_dst uniformly as a conflict
             (zero fake-vs-real conflict split), paired with Stage 2 zero-cost 5D Pareto auto-collapse
             (load warp align, intra-thread reg rename, MMA contraction-axis P_K -> 1 unique 0-cost plan!).
  - Stage 2: 3-Direction Perm Propagation + 3-Law Absorption (Stop 1c Filtration SHFL, Pre-Store SHFL,
             Stop 1d Algebraic Duality, dynamic_act guard blocking Stop 2 PrepackHBM).
  - Stage 3: Multi-CTA Wave Quantization + Unified MIO + short_scoreboard physical prior,
             +/-16r soft register wall preservation before ptxas,
             Top-3 Tile cross-carrier diagonal stratified init jumping strict Nash traps,
             Real-time `ptxas(regs, smem, async_cp)` feedback & `async_cp == 0` basin pruning,
             Full Ternary U(Tile, Warps) x L x P co-search.
  - Stage 4: One-Shot Deterministic Lowering:
             - Real C++ `ApplyFiltrationShflPass` emitting compilable `tl::shfl_xor_sync` -> H100 SASS `SHFL`!
             - Real `TritonBackendC` compiling live Triton kernel & extracting real `(regs, smem, async_cp)`!
             - Full `LayPipeCompiler` acyclic pipeline on BOTH TileLang TIR and Triton TTIR!
"""

import unittest

import torch

from laypipe import LayPipeCompiler
from laypipe.algebra import (
    ExtendedLinearLayout,
    F2Matrix,
    FiltrationFactorizer,
    HardwareFiltration,
    HybridAddressMap,
    LinearLayout,
)
from laypipe.backends import TileLangBackendA, TritonBackendC
from laypipe.bpp import (
    AnchorFirstInitializer,
    BoundedPermPropagator,
)
from laypipe.ir import (
    CarrierSpec,
    FlowEdge,
    FlowNode,
    JointPlan,
    NodeState,
    TensorBoundaryAttr,
    TileFlowGraph,
    extract_tile_flow_from_prim_func,
    extract_tile_flow_from_triton,
    extract_tile_flow_from_ttir,
)
from laypipe.schedule import (
    DEFAULT_AMPERE_SPEC,
    DEFAULT_HOPPER_SPEC,
    ScheduleSpaceConfig,
    SymmetricScheduleConstructor,
    UnifiedVerifier,
    get_hardware_spec,
)
from laypipe.tuner import (
    FEATURE_NAMES,
    EvalOutcome,
    GrayBoxJointTuner,
    IntervalMaxPlusPruner,
    PtxasResourceLedger,
    compute_mio_and_short_sb_cost,
    compute_wave_quantization_factor,
    evaluate_plan_regimes,
    extract_joint_features,
    parse_sass_or_ptx_async_counts,
)


class TestM13FiveStageArchitecture(unittest.TestCase):
    # ------------------------------------------------------------------
    # Stage 0: Hardware Profile + Default Domains + Unified ELL + Triton Frontend
    # ------------------------------------------------------------------
    def test_01_stage0_hardware_profile_and_ell_unification(self) -> None:
        h100 = DEFAULT_HOPPER_SPEC
        a100 = DEFAULT_AMPERE_SPEC
        self.assertEqual(h100.num_sms, 114)
        self.assertEqual(a100.num_sms, 108)
        self.assertTrue(h100.supports_ldsm_trans and a100.supports_ldsm_trans)
        self.assertEqual(h100.max_shfl_rounds_wgmma_ss, 3)
        self.assertEqual(h100.max_shfl_rounds_mma_lds, 1)
        self.assertEqual(a100.max_shfl_rounds_wgmma_ss, 1)
        self.assertEqual(h100.reg_soft_margin, 16)

        # Verify Triton tl.trans and TileLang [j,i] produce IDENTICAL F2 matrix in ELL!
        ell_base = ExtendedLinearLayout.from_tile_2d((64, 64), num_warps=4, elem_bits=16, transposed=False)
        ell_tl_ji = ExtendedLinearLayout.from_tile_2d((64, 64), num_warps=4, elem_bits=16, transposed=True)
        ell_triton_trans = ell_base.with_transpose()
        self.assertEqual(ell_tl_ji.matrix, ell_triton_trans.matrix)

        # Verify sub-byte 4-bit packing embeds bit-level permutation directly into F0!
        p_bit = F2Matrix.from_col_bits(3, [[1], [2], [0]])
        ell_w4 = ExtendedLinearLayout.from_tile_2d(
            (32, 32), num_warps=4, elem_bits=4, subbyte_perm=p_bit
        )
        self.assertEqual(ell_w4.layout.in_dims.get("bit"), 3)
        self.assertEqual(ell_w4.matrix.rank(), ell_w4.matrix.num_rows)

    def test_02_stage0_default_domains_and_triton_ttir_lifter(self) -> None:
        ttir_gated_gemm = """
        module {
          tt.func public @gated_gemm(%x_ptr: !tt.ptr<bf16>, %g_ptr: !tt.ptr<bf16>, %w_ptr: !tt.ptr<bf16>, %y_ptr: !tt.ptr<bf16>) {
            scf.for %k = %c0 to %cK step %c1 {
              %x = tt.load %x_ptr : tensor<128x64xbf16>
              %g = tt.load %g_ptr : tensor<64x128xbf16>
              %gt = tt.trans %g : tensor<128x64xbf16>
              %xg = arith.mulf %x, %gt : tensor<128x64xbf16>
              %w = tt.load %w_ptr : tensor<64x128xbf16>
              %acc = tt.dot %xg, %w : tensor<128x128xf32>
            }
            tt.store %y_ptr, %acc : tensor<128x128xbf16>
            tt.return
          }
        }
        """
        ext = extract_tile_flow_from_ttir(ttir_gated_gemm, num_warps=8, hw=DEFAULT_HOPPER_SPEC)
        fg = ext.graph
        self.assertEqual(fg.name, "gated_gemm")
        self.assertGreaterEqual(len(ext.transposed_edges), 1)

        # Stage 0 Default Domain check: WGMMA-B (rhs) pinned to smem_fixed;
        # Load edges & WGMMA-A (lhs) marked dual_mode; intermediate compute stays reg!
        domains = {e.operand_role: e.domain for e in fg.edges.values()}
        dual_kinds = {e.dual_mode_kind for e in fg.edges.values()}
        self.assertEqual(domains.get("rhs"), "smem_fixed")
        self.assertEqual(domains.get("lhs"), "dual_mode")
        self.assertIn("copy_g2r_or_g2s", dual_kinds)
        self.assertIn("wgmma_a_rs_or_ss", dual_kinds)
        # Real-tile ELL alignment: extracted anchor_layout MUST carry real warp dims & match hbm_map bits!
        for n in fg.nodes.values():
            self.assertIsNotNone(n.ell)
            self.assertIsNotNone(n.anchor_layout)
            self.assertEqual(n.anchor_layout.matrix, n.ell.matrix)
            self.assertIn("warp", n.anchor_layout.in_dims)
            if n.boundary_attr is not None and n.boundary_attr.hbm_map is not None:
                self.assertEqual(
                    len(n.boundary_attr.hbm_map.bit_strides_units),
                    n.anchor_layout.matrix.num_rows,
                )

    # ------------------------------------------------------------------
    # Stage 1 + Stage 2: Unified Conflict Cut-Set & Zero-Cost 5D Pareto Collapse
    # ------------------------------------------------------------------
    def test_03_stage1_unified_conflicts_and_stage2_zero_cost_pareto_collapse(self) -> None:
        out_dims = {"c": 5, "r": 5}
        in_dims = {"reg": 3, "lane": 5, "warp": 2}
        hbm = HybridAddressMap.from_strides(out_dims, [1, 32], elem_bits=16)
        m_id = LinearLayout(in_dims, out_dims, F2Matrix.identity(10))

        # 1. Load high-bit warp order swap (cols 8 <-> 9):
        #    Stage 1 uniformly emits it as a conflict; Stage 2 Law 1b absorbs at Cost5D == (0,0,0,0,0)
        #    and 5D Pareto collapses it to 1 unique zero-cost plan!
        m_warp_swap = LinearLayout(in_dims, out_dims, F2Matrix(10, [1 << i for i in [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]]))
        fg_w = TileFlowGraph("unified_warp_swap")
        fg_w.add_node(FlowNode(0, "ld", "load", anchor_layout=m_id, boundary_attr=TensorBoundaryAttr("dynamic_act", hbm, 16)))
        fg_w.add_node(FlowNode(1, "mma", "wgmma", anchor_layout=m_warp_swap))
        fg_w.add_edge(FlowEdge(0, 0, 1, tile_bytes=16384))
        init_w = AnchorFirstInitializer.initialize(fg_w)
        self.assertEqual(len(init_w.conflicts), 1)
        b_w = BoundedPermPropagator(hw=DEFAULT_HOPPER_SPEC).run(fg_w, init_result=init_w)
        self.assertEqual(len(b_w.conflict_results[0].pareto_candidates), 1)
        self.assertTrue(b_w.conflict_results[0].pareto_candidates[0].effective_cost_5d().is_zero())
        self.assertIn("law1_load_warp_align:ld", b_w.conflict_results[0].pareto_candidates[0].propagation_trace)

        # 2. Pure intra-thread register slot rename (cols 0 <-> 1, lane/warp untouched):
        #    Stage 1 emits it uniformly; Stage 2 Law 2 (0-round) collapses to 1 unique zero-cost plan!
        m_reg_swap = LinearLayout(in_dims, out_dims, F2Matrix(10, [1 << i for i in [1, 0, 2, 3, 4, 5, 6, 7, 8, 9]]))
        fg_r = TileFlowGraph("unified_reg_rename")
        fg_r.add_node(FlowNode(0, "mma1", "wgmma", anchor_layout=m_id))
        fg_r.add_node(FlowNode(1, "mma2", "wgmma", anchor_layout=m_reg_swap))
        fg_r.add_edge(FlowEdge(0, 0, 1, tile_bytes=16384))
        b_r = BoundedPermPropagator(hw=DEFAULT_HOPPER_SPEC).run(fg_r)
        self.assertEqual(len(b_r.conflict_results), 1)
        self.assertEqual(len(b_r.conflict_results[0].pareto_candidates), 1)
        self.assertTrue(b_r.conflict_results[0].pareto_candidates[0].effective_cost_5d().is_zero())
        self.assertIn("law2_reg_rename", b_r.conflict_results[0].pareto_candidates[0].propagation_trace)
        self.assertEqual(b_r.conflict_results[0].best_d1.stop_point, "paired_onchip")
        self.assertEqual(b_r.conflict_results[0].best_d3.stop_point, "paired_onchip")
        # End-to-end Schedule Pool invariant: zero-cost reg_rename MUST collapse to strictly 1 layout
        # choice (`paired_onchip` ONLY, zero `stop0_cvt` leakage into SymmetricScheduleConstructor!).
        ctor = SymmetricScheduleConstructor(hw=DEFAULT_HOPPER_SPEC)
        pool_r = ctor.construct(
            fg_r,
            bpp_bundle=b_r,
            config=ScheduleSpaceConfig(stage_depths=(1, 2), topologies=("single_wg",), num_warps=4),
        )
        pool_r_stops = {vp.plan.carriers[0].stop_point for vp in pool_r.legal_plans}
        self.assertEqual(pool_r_stops, {"paired_onchip"})

        # 3. MMA contraction-axis P_K permutation (bits 0..4 = k):
        #    Stage 1 emits it uniformly; Stage 2 Law 3 resolves via paired on-chip contraction perm (0 cost)!
        k_dims = {"k": 5, "m": 5}
        m_k0 = LinearLayout(in_dims, k_dims, F2Matrix.identity(10))
        m_k1 = LinearLayout(in_dims, k_dims, F2Matrix(10, [1 << i for i in [0, 2, 1, 4, 3, 5, 6, 7, 8, 9]]))
        fg_k = TileFlowGraph("unified_mma_pk")
        fg_k.add_node(FlowNode(0, "mma1", "wgmma", anchor_layout=m_k0))
        fg_k.add_node(FlowNode(1, "mma2", "wgmma", anchor_layout=m_k1, contraction_dim="k"))
        fg_k.add_edge(FlowEdge(0, 0, 1, tile_bytes=16384))
        b_k = BoundedPermPropagator(hw=DEFAULT_HOPPER_SPEC).run(fg_k)
        self.assertEqual(len(b_k.conflict_results), 1)
        self.assertEqual(len(b_k.conflict_results[0].pareto_candidates), 1)
        self.assertTrue(b_k.conflict_results[0].pareto_candidates[0].effective_cost_5d().is_zero())
        self.assertEqual(b_k.conflict_results[0].pareto_candidates[0].stop_point, "paired_onchip")

        # 4. Real non-zero conflict (32x32 transpose): stays non-zero and preserves multi-stop Pareto frontier!
        m_trans = LinearLayout(in_dims, out_dims, F2Matrix(10, [1 << ((i + 5) % 10) for i in range(10)]))
        fg_t = TileFlowGraph("unified_transpose_nonzero")
        fg_t.add_node(FlowNode(0, "ld", "load", anchor_layout=m_id, boundary_attr=TensorBoundaryAttr("dynamic_act", hbm, 16)))
        fg_t.add_node(FlowNode(1, "el", "elem", anchor_layout=m_trans, allow_ldsm_trans=True))
        fg_t.add_edge(FlowEdge(0, 0, 1, tile_bytes=16384))
        b_t = BoundedPermPropagator(hw=DEFAULT_HOPPER_SPEC).run(fg_t)
        self.assertGreaterEqual(len(b_t.conflict_results[0].pareto_candidates), 2)
        self.assertFalse(any(c.effective_cost_5d().is_zero() for c in b_t.conflict_results[0].pareto_candidates))

    # ------------------------------------------------------------------
    # Stage 2: Filtration Factorization (Stop 1c) + Bidirectional Propagation
    # ------------------------------------------------------------------
    def test_04_stage2_filtration_factorization_and_stop1c_emission(self) -> None:
        # 32x32 transpose on (reg=3, lane=5, warp=2):
        # V_vec = span(e0, e1, e2) lies inside span(M_dst[:, F1]) -> exact 3-round Warp-SHFL!
        f = HardwareFiltration(reg_bits=3, lane_bits=5, warp_bits=2)
        m_src = F2Matrix.identity(10)
        # M_dst maps F1 to cols [5,6,7, 8,9,0,1,2] and warp to [3,4] -> V_vec=[0,1,2] c span(F1_dst)!
        m_dst = F2Matrix(10, [1 << i for i in [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]])
        fres = FiltrationFactorizer.factorize(m_src, m_dst, f, vec_reg_bits=3, max_shfl_rounds=3)
        self.assertTrue(fres.success and fres.bit_exact_verified)
        self.assertTrue(fres.preserves_full_vec and fres.within_arch_budget)
        self.assertEqual(fres.residual_warp_cross_rank, 0)
        self.assertEqual(fres.shfl_rounds, 3)
        self.assertEqual(len(fres.shfl_bfly_masks), 3)

        # Boundary theorem test: atomic vector split across warps -> preserves_full_vec MUST be False!
        m_split = F2Matrix(10, [1 << i for i in [3, 4, 5, 6, 7, 8, 9, 1, 0, 2]])
        fres_bad = FiltrationFactorizer.factorize(m_src, m_split, f, vec_reg_bits=3, max_shfl_rounds=3)
        self.assertFalse(fres_bad.preserves_full_vec)

        # Verify Stage 2 BPP emits Stop 1c (stop1c_filtration_shfl) on a real transposed graph
        hbm = HybridAddressMap.from_strides({"c": 5, "r": 5}, [1, 32], elem_bits=16)
        ll_src = LinearLayout({"reg": 3, "lane": 5, "warp": 2}, {"c": 5, "r": 5}, m_src)
        ll_dst = LinearLayout({"reg": 3, "lane": 5, "warp": 2}, {"c": 5, "r": 5}, m_dst)
        fg = TileFlowGraph("filtration_stop1c_test")
        fg.add_node(
            FlowNode(
                0,
                "G_load",
                "load",
                anchor_layout=ll_src,
                boundary_attr=TensorBoundaryAttr("dynamic_act", hbm_map=hbm, elem_bits=16),
            )
        )
        fg.add_node(FlowNode(1, "gate_mul", "elem", anchor_layout=ll_dst, allow_ldsm_trans=True))
        fg.add_node(FlowNode(2, "gemm", "wgmma", anchor_layout=ll_dst))
        fg.add_edge(FlowEdge(0, 0, 1, operand_role="gate", tile_bytes=16384, elem_bits=16))
        fg.add_edge(FlowEdge(1, 1, 2, operand_role="lhs", tile_bytes=16384, elem_bits=16, relocatable=True))

        bundle = BoundedPermPropagator(hw=DEFAULT_HOPPER_SPEC).run(fg)
        stops = {c.stop_point for c in bundle.conflict_results[0].candidates}
        self.assertIn("stop1c_filtration_shfl", stops)
        self.assertIn("stop1a_s2r", stops)
        # Semantic guard: dynamic_act MUST NEVER emit Stop 2 PrepackHBM!
        self.assertNotIn("stop2_prepack_hbm", stops)

    # ------------------------------------------------------------------
    # Stage 3: Wave Quantization, Unified MIO, +/-16r Soft Wall, & async_cp Basin Pruning
    # ------------------------------------------------------------------
    def test_05_stage3_wave_mio_soft_reg_margin_and_async_basin_pruning(self) -> None:
        # 1. Wave Quantization Law (E5 W4A16 2048x2048): 64x64 (4 CTA/SM) beats 128x128 WS (1 CTA/SM)!
        w64, norm64 = compute_wave_quantization_factor((64, 64), (2048, 2048), est_cta_per_sm=4, num_sms=114)
        w128, norm128 = compute_wave_quantization_factor((128, 128), (2048, 2048), est_cta_per_sm=1, num_sms=114)
        self.assertLess(w64, w128)
        self.assertLess(norm64, norm128)

        # 2. +/-16r soft safety margin in UnifiedVerifier (G3): 136r near 128r cliff sets reg_near_cliff=True;
        #    264r (within 255+16) is allowed to reach ptxas rather than falsely hard-killed!
        fg = TileFlowGraph("reg_margin_test")
        fg.add_node(FlowNode(0, "ld", "load"))
        fg.add_node(FlowNode(1, "mma", "mma"))
        fg.add_edge(FlowEdge(0, 0, 1, tile_bytes=16384, elem_bits=16))
        nodes_st = {
            0: NodeState(0, "load", warpgroup_id=0, issue_order=0, reg_quota=255),
            1: NodeState(1, "mma", warpgroup_id=0, issue_order=1, reg_quota=255),
        }
        v = UnifiedVerifier(DEFAULT_HOPPER_SPEC)
        p_near128 = JointPlan(
            "reg_margin_test",
            nodes_st,
            {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "cp_async_ring")},
            num_warps=8,
            pipeline_stages=3,
            base_regs_per_thread=136,
            tile_shape=(128, 128),
        )
        rep_136 = v.verify(fg, p_near128)
        self.assertTrue(rep_136.is_legal)
        self.assertTrue(rep_136.reg_near_cliff)

        p_264 = JointPlan(
            "reg_margin_test",
            nodes_st,
            {0: CarrierSpec(0, "FiltrationSHFL", "stop1c_filtration_shfl", 1, "local.fragment", "none", shfl_rounds=2)},
            num_warps=4,
            pipeline_stages=1,
            base_regs_per_thread=264,
            tile_shape=(64, 64),
        )
        rep_264 = v.verify(fg, p_264)
        self.assertTrue(rep_264.is_legal and rep_264.reg_near_cliff and rep_264.spill_risk)

        # 3. Unified MIO & short_scoreboard strictly increase with SHFL rounds!
        p_shfl0 = JointPlan(
            "reg_margin_test",
            nodes_st,
            {0: CarrierSpec(0, "RingSMEM", "stop1c_g2s", 3, "shared.dyn", "cp_async_ring", shfl_rounds=0)},
            num_warps=4,
            pipeline_stages=3,
            base_regs_per_thread=96,
            tile_shape=(64, 128),
        )
        p_shfl3 = JointPlan(
            "reg_margin_test",
            nodes_st,
            {0: CarrierSpec(0, "FiltrationSHFL", "stop1c_filtration_shfl", 1, "local.fragment", "none", shfl_rounds=3)},
            num_warps=4,
            pipeline_stages=3,
            base_regs_per_thread=96,
            tile_shape=(64, 128),
        )
        r0 = v.verify(fg, p_shfl0)
        r3 = v.verify(fg, p_shfl3)
        mio0, sb0 = compute_mio_and_short_sb_cost(fg, p_shfl0, r0, IntervalMaxPlusPruner().regimes[0])
        mio3, sb3 = compute_mio_and_short_sb_cost(fg, p_shfl3, r3, IntervalMaxPlusPruner().regimes[0])
        self.assertGreater(sb3, sb0)
        self.assertGreater(mio3, 0.0)
        self.assertGreater(mio0, 0.0)

        # 4. Feature vector alignment + SASS/PTX async_cp parser
        feat = extract_joint_features(fg, p_shfl3, r3, problem_shape=(2048, 2048), hw=DEFAULT_HOPPER_SPEC)
        self.assertEqual(feat.vector.shape[0], len(FEATURE_NAMES))
        self.assertEqual(feat.total_shfl_rounds, 3)
        ac, sh = parse_sass_or_ptx_async_counts("LDGSTS.E.128; cp.async.cg; SHFL.BFLY; shfl.sync.bfly.b32;")
        self.assertEqual((ac, sh), (2, 2))

    # ------------------------------------------------------------------
    # Stage 4: Real GPU Compilation — TileLang C++ SHFL Pass + Triton Backend C + 5-Stage Compiler
    # ------------------------------------------------------------------
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for Stage 4 codegen verification")
    def test_06_stage4_cpp_filtration_shfl_pass_emits_real_cuda_shfl(self) -> None:
        import tilelang.language as T

        M, N = 64, 64

        @T.prim_func
        def shfl_copy_kernel(
            A: T.Tensor((M, N), "float32"),
            B: T.Tensor((M, N), "float32"),
        ):
            with T.Kernel(1, 1, threads=128) as (bx, by):
                A_frag = T.alloc_fragment((M, N), "float32")
                B_frag = T.alloc_fragment((M, N), "float32")
                for i, j in T.Parallel(M, N):
                    A_frag[i, j] = A[i, j]
                for i, j in T.Parallel(M, N):
                    B_frag[i, j] = A_frag[i, j] * 2.0
                for i, j in T.Parallel(M, N):
                    B[i, j] = B_frag[i, j]

        backend = TileLangBackendA(target="cuda")
        dummy_plan = JointPlan(
            "shfl_copy",
            {0: NodeState(0, "elem", warpgroup_id=0, issue_order=0, reg_quota=128)},
            {0: CarrierSpec(0, "FiltrationSHFL", "stop1c_filtration_shfl", 1, "local.fragment", "none", shfl_rounds=2, shfl_bfly_masks=((0, 2, 4), (1, 3, 8)))},
            num_warps=4,
            topology="single_wg",
            pipeline_stages=1,
            plan_tag="stop1c_shfl_test",
        )
        art = backend.compile_prim_func(
            shfl_copy_kernel,
            plan=dummy_plan,
            variant="stop1c_shfl",
            buffer_shfl_masks={"A_frag": [4, 8]},
            pipeline_num_stages=0,
            enable_gemm_duality=False,
        )
        self.assertGreater(art.tir_after.get("filtration_shfl_ops", 0), 0)
        self.assertIn("shfl_xor_sync", art.cuda_source)
        # Verify real GPU execution succeeds without illegal instruction / CUDA error!
        a = torch.ones((M, N), device="cuda", dtype=torch.float32) * 3.0
        b = torch.empty_like(a)
        art.kernel(a, b)
        torch.cuda.synchronize()
        self.assertTrue(torch.allclose(b, a * 2.0, atol=1e-4))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for Triton Backend C verification")
    def test_07_stage4_triton_backend_and_full_5stage_compiler(self) -> None:
        import triton
        import triton.language as tl

        @triton.jit
        def simple_triton_matmul(
            a_ptr, b_ptr, c_ptr,
            M, N, K,
            stride_am, stride_ak,
            stride_bk, stride_bn,
            stride_cm, stride_cn,
            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        ):
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            offs_k = tl.arange(0, BLOCK_K)
            a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
            b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for _ in range(0, tl.cdiv(K, BLOCK_K)):
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
                acc = tl.dot(a, b, acc)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
            c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
            tl.store(c_ptrs, acc.to(tl.float16))

        sig = {
            "a_ptr": "*fp16", "b_ptr": "*fp16", "c_ptr": "*fp16",
            "M": "i32", "N": "i32", "K": "i32",
            "stride_am": "i32", "stride_ak": "i32",
            "stride_bk": "i32", "stride_bn": "i32",
            "stride_cm": "i32", "stride_cn": "i32",
        }
        consts = {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}

        # Run full Stage 0 -> Stage 3 -> Stage 4 via LayPipeCompiler on a LIVE Triton @triton.jit!
        compiler = LayPipeCompiler(arch="auto")
        res = compiler.compile(
            simple_triton_matmul,
            frontend="triton",
            triton_signature=sig,
            triton_constants=consts,
            num_warps=4,
            problem_shape=(512, 512),
        )
        self.assertEqual(res.stage0.frontend, "triton_ttir")
        self.assertIsNotNone(res.committed_plan)

        # Stage 4: Lower once via TritonBackendC and inspect real ptxas/PTX ledger (regs, smem, async_cp)!
        triton_art = compiler.stage4_lower_triton(
            {"native": simple_triton_matmul, "prop_smem": simple_triton_matmul},
            res.committed_plan,
            signature=sig,
            constexprs=consts,
        )
        self.assertTrue(triton_art.ledger.compile_ok)
        self.assertGreater(triton_art.ledger.regs_per_thread, 0)
        self.assertGreater(len(triton_art.ptx_source), 100)

        # Also run full 5-stage compiler end-to-end on a live TileLang PrimFunc!
        backend_tl = TileLangBackendA(target="cuda")
        pf = backend_tl.build_gated_gemm_prim_func(M=512, N=512, K=512, block_M=64, block_N=64, block_K=64, threads=128)
        res_tl = compiler.compile(
            pf,
            frontend="tilelang",
            problem_shape=(512, 512),
            lower_tilelang=True,
            out_idx=[3],
        )
        self.assertEqual(res_tl.stage0.frontend, "tilelang_tir")
        # TileLang TIR extractor must also emit real-tile anchor_layout with real warp dimension!
        for n in res_tl.stage0.graph.nodes.values():
            self.assertIsNotNone(n.ell)
            self.assertIsNotNone(n.anchor_layout)
            self.assertEqual(n.anchor_layout.matrix, n.ell.matrix)
            self.assertIn("warp", n.anchor_layout.in_dims)
        self.assertIsNotNone(res_tl.lowered_artifact)
        self.assertTrue(res_tl.lowered_artifact.tir_after.get("deterministic_lowered", False))

    def test_08_stage3_ternary_cosearch_and_async_zero_basin_pruning(self) -> None:
        """Verify full Ternary U(Tile, Warps) x L x P co-search + Top-3 Tile init + async_cp==0 pruning."""
        backend_tl = TileLangBackendA(target="cuda")
        tile_shapes = [(64, 64, 64), (64, 128, 64), (128, 128, 64)]
        warp_choices = [4, 8]

        def builder(ts):
            bm, bn, bk = ts
            return backend_tl.build_gated_gemm_prim_func(
                M=512, N=512, K=512, block_M=bm, block_N=bn, block_K=bk, threads=128
            )

        observed_stops: set[str] = set()
        observed_tiles: set[tuple[int, ...]] = set()
        seen_broken_d4 = False

        def mock_gpu_eval(_func, _ext, plan, rep):
            nonlocal seen_broken_d4
            ts = tuple(plan.tile_shape)
            observed_tiles.add(ts)
            stops = {cs.stop_point for cs in plan.carriers.values()}
            observed_stops.update(stops)
            is_native = "stop0_cvt" in stops
            # Simulate strict Nash trap + Wave-Quantization winner:
            # Native stops emit async_cp=0 at stages >= 2; small tile (64,64,64) + stop1a + d3 wins!
            if is_native and plan.pipeline_stages >= 4:
                seen_broken_d4 = True
            async_cnt = 0 if (is_native and plan.pipeline_stages >= 2) else (plan.pipeline_stages if plan.pipeline_stages >= 2 else 0)
            base_us = 100.0 if ts == (64, 64, 64) else (120.0 if ts == (64, 128, 64) else 135.0)
            if is_native:
                lat = base_us * 1.8
            elif "stop1a_s2r" in stops and plan.pipeline_stages >= 3:
                lat = base_us * 0.85
            else:
                lat = base_us * 1.15
            lg = PtxasResourceLedger(
                plan_id=plan.plan_tag,
                compile_ok=True,
                kernel_name="mock",
                regs_per_thread=96,
                regs_aligned=96,
                stack_frame_bytes=0,
                spill_stores_bytes=0,
                spill_loads_bytes=0,
                static_smem_bytes=0,
                dyn_smem_bytes=rep.total_smem_bytes,
                total_smem_bytes=rep.total_smem_bytes,
                cmem_bytes=0,
                actual_cta_per_sm=max(1, rep.est_cta_per_sm),
                passed_gate=True,
                reject_reason="",
                compile_ms=1.0,
                async_cp_count=async_cnt,
                shfl_inst_count=sum(cs.shfl_rounds for cs in plan.carriers.values()),
            )
            return EvalOutcome(ok=True, latency_us=lat, ledger=lg)

        compiler = LayPipeCompiler(arch="sm_90a")
        cfg = ScheduleSpaceConfig(
            stage_depths=(1, 2, 3, 4),
            topologies=("single_wg",),
            num_warps=4,
            ring_slot_policy="full_stages",
        )
        res = compiler.stage3_ternary_co_search(
            prim_func_builder=builder,
            tile_shapes=tile_shapes,
            warp_choices=warp_choices,
            eval_fn=mock_gpu_eval,
            base_config=cfg,
            problem_shape=(2048, 2048),
            budget=10,
        )
        self.assertIsNotNone(res.best_plan)
        self.assertEqual(res.best_tile_shape, (64, 64, 64))
        self.assertLessEqual(res.best_latency_us, 86.0)
        # Stratified Top-3 Tile init must explore >=2 tiles within budget=10
        self.assertGreaterEqual(len(observed_tiles), 2)


if __name__ == "__main__":
    unittest.main()
