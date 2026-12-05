"""M12 End-to-End Verification: First-Class NVIDIA Ampere A100 (sm_80) Support.

Verifies architecture-aware capability gating across the entire LayPipe stack:
  1. Hardware spec & UnifiedVerifier (163 KiB SMEM wall, 81.5 KiB 2-CTA cliff, rejecting
     Hopper-only ws_* topologies, Post-WS async WGMMA, and TMA-only protocols on sm_80).
  2. HierarchicalCopyAnalyzer & BoundedPermPropagator (TMA disabled -> cp.async.16B + cp_async_ring).
  3. SymmetricScheduleConstructor & ScheduleSpaceConfig.for_arch("sm_80") (0 WS plans generated).
  4. SymmetricMutationEngine, IntervalMaxPlusPruner(arch="sm_80"), features.py SMEM scaling,
     and GrayBoxJointTuner end-to-end on sm_80.
  5. Real TileLangBackendA(target=sm_80) lowering + real nvcc --cubin -arch=sm_80 compilation
     via PtxasFirstGate across Dense GEMM, W4A16 (RS + FastSubByteCast + Duality),
     FusedMoE (RS -> SS scope relocation), and safe degradation of WS plans on sm_80.
  6. Real PtxDirectBackendB(arch="sm_80") standalone PTX (.version 8.0, .target sm_80)
     assembled cleanly by ptxas -arch=sm_80.
"""

from __future__ import annotations

import pytest
import tilelang
import tvm

from laypipe.algebra import F2Matrix, HierarchicalCopyAnalyzer
from laypipe.backends import PtxDirectBackendB, TileLangBackendA
from laypipe.bench.fa3_bench import build_official_fa3_fp16_prim_func
from laypipe.bench.operator_taxonomy_bench import (
    build_dense_gemm_fp16_prim_func,
    build_fusedmoe_shared_gate_up_prim_func,
    build_subbyte_linear_prim_func,
)
from laypipe.bpp import BoundedPermPropagator
from laypipe.ir import (
    CarrierSpec,
    JointPlan,
    NodeState,
    extract_tile_flow_from_prim_func,
)
from laypipe.bench.registry_17ops import OPERATOR_REGISTRY_17, get_operator_spec
from laypipe.schedule import (
    DEFAULT_AMPERE_SPEC,
    DEFAULT_HOPPER_SPEC,
    GpuHardwareSpec,
    ScheduleSpaceConfig,
    SymmetricScheduleConstructor,
    UnifiedVerifier,
    get_hardware_spec,
)
from laypipe.tuner import (
    AMPERE_SIX_HARDWARE_REGIMES,
    EvalOutcome,
    GrayBoxJointTuner,
    IntervalMaxPlusPruner,
    PtxasCompileItem,
    PtxasFirstGate,
    PtxasGatePolicy,
    SymmetricMutationEngine,
    extract_joint_features,
    get_hardware_regimes,
)


def test_ampere_hardware_spec_and_verifier_laws() -> None:
    """Verify A100 capability flags, 163 KiB SMEM wall, and Hopper-feature rejection."""
    assert GpuHardwareSpec is type(DEFAULT_HOPPER_SPEC)
    amp = get_hardware_spec("sm_80")
    assert amp == DEFAULT_AMPERE_SPEC
    assert get_hardware_spec("a100") == DEFAULT_AMPERE_SPEC
    assert amp.arch == "sm_80"
    assert amp.c_smem_bytes == 166_912
    assert amp.smem_2cta_cliff_bytes == 83_456
    assert amp.supports_tma is False
    assert amp.supports_wgmma is False
    assert amp.supports_mma_sr is True
    assert DEFAULT_HOPPER_SPEC.supports_mma_sr is False
    assert amp.supports_warp_specialization is False
    assert amp.supports_setmaxnreg is False
    assert amp.supports_fp8_tensorcore is False
    assert amp.default_ring_slot_policy == "cp_async_minus_one"

    # Secondary Ampere / Ada checks
    assert get_hardware_spec("sm_86").c_smem_bytes == 101_376
    assert get_hardware_spec("sm_86").supports_fp8_tensorcore is False
    assert get_hardware_spec("sm_89").supports_fp8_tensorcore is True
    assert get_hardware_spec("sm_89").supports_warp_specialization is False
    assert get_hardware_spec("sm_90a") == DEFAULT_HOPPER_SPEC

    fg = get_operator_spec("bf16_gated_gemm").graph
    v_amp = UnifiedVerifier(DEFAULT_AMPERE_SPEC)
    v_hop = UnifiedVerifier(DEFAULT_HOPPER_SPEC)

    # 1. Hopper ws_1cons topology must be REJECTED on A100
    ws_nodes = {
        op_id: NodeState(
            op_id=op_id,
            op_kind=n.op_kind,
            warpgroup_id=0 if n.op_kind == "load" else 1,
            issue_order=i,
            reg_quota=40 if n.op_kind == "load" else 232,
        )
        for i, (op_id, n) in enumerate(sorted(fg.nodes.items()))
    }
    basic_carriers = {
        eid: CarrierSpec(eid, "RegDirect", "stop1b_g2r", 1, "local.fragment", "none")
        for eid in fg.edges
    }
    ws_plan = JointPlan(
        graph_name=fg.name,
        node_states=ws_nodes,
        carriers=basic_carriers,
        num_warps=8,
        topology="ws_1cons",
        pipeline_stages=3,
    )
    rep_ws = v_amp.verify(fg, ws_plan)
    assert not rep_ws.is_legal
    assert any("Warp Specialization" in msg for msg in rep_ws.violations)

    # 2. Hopper post_ws_schedule='async_wg' must be REJECTED on A100
    pws_plan = JointPlan(
        graph_name=fg.name,
        node_states={
            op_id: NodeState(op_id=op_id, op_kind=n.op_kind, warpgroup_id=0, issue_order=i, reg_quota=255)
            for i, (op_id, n) in enumerate(sorted(fg.nodes.items()))
        },
        carriers=basic_carriers,
        num_warps=8,
        topology="single_wg",
        pipeline_stages=3,
        post_ws_schedule="async_wg",
    )
    rep_pws = v_amp.verify(fg, pws_plan)
    assert not rep_pws.is_legal
    assert any("post_ws_schedule" in msg for msg in rep_pws.violations)

    # 3. TMA-only sync_protocol must be REJECTED on A100
    tma_carriers = dict(basic_carriers)
    first_eid = next(iter(sorted(fg.edges)))
    tma_carriers[first_eid] = CarrierSpec(
        first_eid, "RingSMEM", "stop1c_g2s", 2, "shared.dyn", "tma_mbarrier"
    )
    tma_plan = JointPlan(
        graph_name=fg.name,
        node_states=pws_plan.node_states,
        carriers=tma_carriers,
        num_warps=8,
        topology="single_wg",
        pipeline_stages=3,
    )
    rep_tma = v_amp.verify(fg, tma_plan)
    assert not rep_tma.is_legal
    assert rep_tma.async_contract_ok is False
    assert any("TMA" in msg for msg in rep_tma.violations)

    # 4. 180 KiB SMEM plan: LEGAL on Hopper (227 KiB), ILLEGAL on Ampere (163 KiB)
    big_smem_plan = JointPlan(
        graph_name=fg.name,
        node_states=pws_plan.node_states,
        carriers=basic_carriers,
        num_warps=8,
        topology="single_wg",
        pipeline_stages=2,
        scratch_smem_bytes=184_320,  # 180 KiB
    )
    assert v_hop.verify(fg, big_smem_plan).is_legal is True
    rep_big_amp = v_amp.verify(fg, big_smem_plan)
    assert rep_big_amp.is_legal is False
    assert any("SMEM capacity wall" in msg for msg in rep_big_amp.violations)

    # 5. Legal A100 plan below 81.5 KiB gets >= 2 CTAs/SM; at 100 KiB drops to 1 CTA/SM
    small_plan = JointPlan(
        graph_name=fg.name,
        node_states=pws_plan.node_states,
        carriers=basic_carriers,
        num_warps=4,
        topology="single_wg",
        pipeline_stages=2,
        scratch_smem_bytes=65_536,  # 64 KiB < 81.5 KiB
    )
    med_plan = JointPlan(
        graph_name=fg.name,
        node_states=pws_plan.node_states,
        carriers=basic_carriers,
        num_warps=4,
        topology="single_wg",
        pipeline_stages=2,
        scratch_smem_bytes=102_400,  # 100 KiB > 81.5 KiB
    )
    rep_small = v_amp.verify(fg, small_plan)
    rep_med = v_amp.verify(fg, med_plan)
    assert rep_small.is_legal and rep_small.max_cta_by_smem >= 2
    assert rep_med.is_legal and rep_med.max_cta_by_smem == 1


def test_copy_analyzer_and_bpp_no_tma_on_ampere() -> None:
    """Verify CopyAnalyzer downgrades TMA -> cp.async.16B and BPP emits cp_async_ring on A100."""
    rep_hop = HierarchicalCopyAnalyzer.analyze_g2s(
        F2Matrix.identity(8), elem_bits=16, supports_tma=True
    )
    rep_amp = HierarchicalCopyAnalyzer.analyze_g2s(
        F2Matrix.identity(8), elem_bits=16, supports_tma=False
    )
    assert rep_hop.can_tma is True
    assert rep_amp.can_tma is False
    assert rep_amp.tma_splits == 0
    assert rep_amp.can_cp_async is True
    assert rep_amp.selected_inst == "cp.async.16B"

    prop_amp = BoundedPermPropagator(supports_tma=False)
    for op_id in ("bf16_gated_gemm", "marlin_w4a16"):
        fg = get_operator_spec(op_id).graph
        bundle = prop_amp.run(fg)
        for cr in bundle.conflict_results:
            for cand in cr.candidates:
                assert cand.carrier_spec.sync_protocol != "tma_mbarrier"
                if cand.carrier_spec.storage_scope == "shared.dyn" and cand.carrier_spec.version_count >= 2:
                    assert cand.carrier_spec.sync_protocol == "cp_async_ring"


def test_schedule_constructor_excludes_ws_on_ampere() -> None:
    """SymmetricScheduleConstructor(DEFAULT_AMPERE_SPEC) must emit 0 WS plans even under Hopper config."""
    cfg_amp = ScheduleSpaceConfig.for_arch("sm_80")
    assert cfg_amp.topologies == ("single_wg", "overlap")
    assert cfg_amp.ws_reg_profiles == ()
    assert cfg_amp.post_ws_schedules == ("none",)
    assert cfg_amp.ring_slot_policy == "cp_async_minus_one"

    # Even if a caller accidentally passes Hopper topologies/post_ws_schedules,
    # SymmetricScheduleConstructor(DEFAULT_AMPERE_SPEC) must cleanly filter them out!
    hopper_cfg = ScheduleSpaceConfig(
        stage_depths=(1, 2, 3, 4),
        topologies=("single_wg", "overlap", "ws_1cons", "ws_2cons"),
        ws_reg_profiles=((40, 232), (24, 240)),
        post_ws_schedules=("none", "async_wg"),
        max_candidates=256,
    )
    ctor = SymmetricScheduleConstructor(hw=DEFAULT_AMPERE_SPEC)
    for spec in OPERATOR_REGISTRY_17:
        fg = spec.graph
        pool = ctor.construct(fg, config=hopper_cfg)
        assert len(pool.legal_plans) > 0, f"Expected legal Ampere plans for {fg.name}"
        for vp in pool.legal_plans:
            assert not vp.plan.topology.startswith("ws_"), f"WS leaked on A100: {vp.plan.plan_tag}"
            assert vp.plan.post_ws_schedule == "none"
            assert vp.report.total_smem_bytes <= DEFAULT_AMPERE_SPEC.c_smem_bytes
            for cs in vp.plan.carriers.values():
                assert cs.sync_protocol != "tma_mbarrier"


def test_ampere_mutations_pruner_features_and_graybox_bo() -> None:
    """Verify A100 mutations, 6-regime pruner, SMEM feature normalization, and Gray-Box BO."""
    assert get_hardware_regimes("sm_80") == AMPERE_SIX_HARDWARE_REGIMES
    fg = get_operator_spec("fp8_fa3_hd128").graph
    ctor = SymmetricScheduleConstructor(hw=DEFAULT_AMPERE_SPEC)
    pool = ctor.construct(fg, config=ScheduleSpaceConfig.for_arch("sm_80", max_candidates=128))
    assert len(pool.legal_plans) > 0

    # Check features.py normalizes against A100's 166,912 B SMEM ceiling (not H100's 232,448 B)
    vp0 = pool.legal_plans[0]
    feat = extract_joint_features(fg, vp0.plan, vp0.report, regimes=AMPERE_SIX_HARDWARE_REGIMES)
    expected_margin_cap = (166_912.0 - vp0.report.total_smem_bytes) / 166_912.0
    expected_margin_2cta = (83_456.0 - vp0.report.total_smem_bytes) / 83_456.0
    from laypipe.tuner.features import FEATURE_NAMES

    idx_cap = FEATURE_NAMES.index("smem_margin_cap")
    idx_2cta = FEATURE_NAMES.index("smem_margin_2cta")
    assert abs(float(feat.vector[idx_cap]) - expected_margin_cap) < 1e-6
    assert abs(float(feat.vector[idx_2cta]) - expected_margin_2cta) < 1e-6

    # Check SymmetricMutationEngine never emits ws_* and still flips RS <-> SS via coupled_storage_reg
    mut = SymmetricMutationEngine(verifier=UnifiedVerifier(DEFAULT_AMPERE_SPEC))
    assert all(not t.startswith("ws_") for t in mut.topology_choices)
    assert mut.ws_reg_profiles == ()
    neighbors = mut.propose_neighbors(fg, vp0.plan)
    assert len(neighbors) > 0
    for prop in neighbors:
        assert not prop.verified.plan.topology.startswith("ws_")
        assert prop.verified.plan.post_ws_schedule == "none"
        assert prop.verified.report.is_legal
    sr_moves = [p for p in neighbors if p.move_name == "coupled_storage_reg"]
    assert len(sr_moves) > 0, "Expected non-WS RS<->SS coupled_storage_reg saddle jump on A100"

    # End-to-end Gray-Box BO run on A100
    pruner = IntervalMaxPlusPruner(arch="sm_80")
    assert pruner.regimes == AMPERE_SIX_HARDWARE_REGIMES
    tuner = GrayBoxJointTuner(pruner=pruner, mutation_engine=mut)

    def _synthetic_a100_eval(plan: JointPlan, report) -> EvalOutcome:
        # Favor deeper cp.async stages + 2-CTA/SM occupancy
        lat = 100.0 / max(1, plan.pipeline_stages) * (1.0 if report.est_cta_per_sm >= 2 else 1.25)
        return EvalOutcome(ok=True, latency_us=lat)

    res = tuner.tune(
        fg,
        pool.legal_plans,
        _synthetic_a100_eval,
        budget=10,
        allow_dynamic_mutations=True,
    )
    assert res.best_plan is not None
    assert not res.best_plan.topology.startswith("ws_")
    assert res.best_plan.post_ws_schedule == "none"
    assert res.best_report is not None and res.best_report.is_legal

    # Also verify co_search_tile_shapes honors hw=DEFAULT_AMPERE_SPEC cleanly
    co_res = tuner.co_search_tile_shapes(
        prim_func_builder=lambda ts: build_dense_gemm_fp16_prim_func(
            512, 512, 512, block_M=ts[0], block_N=ts[1], block_K=32, num_stages=2, threads=128
        ),
        tile_shapes=((64, 64), (128, 64)),
        base_config=ScheduleSpaceConfig.for_arch("sm_80", stage_depths=(1, 2, 3), max_candidates=32),
        eval_fn=lambda fn, ext, plan, rep: EvalOutcome(ok=True, latency_us=50.0 / max(1, plan.pipeline_stages)),
        budget=6,
        hw=DEFAULT_AMPERE_SPEC,
    )
    assert co_res.best_plan is not None
    assert not co_res.best_plan.topology.startswith("ws_")
    assert co_res.best_plan.post_ws_schedule == "none"


def test_backend_tilelang_and_ptxas_gate_real_sm80_compilation() -> None:
    """Compile real TileLang kernels to sm_80 via TileLangBackendA + verify real nvcc sm_80 CUBINs."""
    target_sm80 = tvm.target.Target({"kind": "cuda", "arch": "sm_80"})
    backend = TileLangBackendA(target=target_sm80)
    assert backend.arch == "sm_80"
    assert backend.hw == DEFAULT_AMPERE_SPEC

    gate = PtxasFirstGate(
        policy=PtxasGatePolicy(
            arch="sm_80",
            max_stack_bytes=1024,
            max_spill_bytes=1024,
            min_cta_per_sm=1,
            max_workers=2,
        )
    )
    assert gate.policy.arch == "sm_80"
    assert gate.hw == DEFAULT_AMPERE_SPEC

    dummy = {0: NodeState(0, "wgmma", 0, 0)}

    # 1. Dense FP16 GEMM (d=3, single_wg)
    raw_gemm = build_dense_gemm_fp16_prim_func(
        1024, 1024, 1024, block_M=128, block_N=128, block_K=32, num_stages=2, threads=128
    )
    ext_gemm = extract_tile_flow_from_prim_func(raw_gemm)
    art_gemm = backend.lower_from_joint_plan(
        raw_gemm,
        ext_gemm,
        JointPlan("a100_gemm_d3", dummy, {}, num_warps=4, topology="single_wg", pipeline_stages=3),
        out_idx=None,
    )

    # 2. W4A16 Quantized Linear (RS + half2 FastSubByteCast + Algebraic Duality)
    raw_w4 = build_subbyte_linear_prim_func(
        M=1024, N=1024, K=1024, elem_bits=4, block_M=64, block_N=64, block_K=64, num_stages=2, threads=128
    )
    ext_w4 = extract_tile_flow_from_prim_func(raw_w4)
    wf_eid = ext_w4.buffer_to_edge_ids["Wf_s"][0]
    # 2a. W4A16 default on sm_80: native Ampere SR (no unnecessary GEMM Duality transpose!) + half2 SIMD
    art_w4_sr = backend.lower_from_joint_plan(
        raw_w4,
        ext_w4,
        JointPlan(
            "a100_w4a16_native_sr_d3",
            dummy,
            {wf_eid: CarrierSpec(wf_eid, "RegDirect", "none", 1, "local.fragment", "none")},
            num_warps=4,
            topology="single_wg",
            pipeline_stages=3,
        ),
        enable_fast_subbyte_cast=True,
        out_idx=None,
    )
    assert art_w4_sr.tir_after["gemm_duality_applied"] is False
    assert art_w4_sr.tir_after["fast_subbyte_casts"] > 0
    assert "mma_sync" in art_w4_sr.cuda_source

    # 2b. W4A16 explicit Duality-RS on sm_80 (still supported when requested!)
    art_w4 = backend.lower_from_joint_plan(
        raw_w4,
        ext_w4,
        JointPlan(
            "a100_w4a16_dual_rs_d3",
            dummy,
            {wf_eid: CarrierSpec(wf_eid, "RegDirect", "none", 1, "local.fragment", "none")},
            num_warps=4,
            topology="single_wg",
            pipeline_stages=3,
        ),
        enable_gemm_duality=True,
        enable_fast_subbyte_cast=True,
        out_idx=None,
    )
    assert art_w4.tir_after["gemm_duality_applied"] is True
    assert art_w4.tir_after["fast_subbyte_casts"] > 0
    assert "mma_sync" in art_w4.cuda_source
    assert "sub2" in art_w4.cuda_source

    # 2c. Default (auto) enable_gemm_duality=None on sm_80 uses native Ampere SR mma_sync (no duality)
    #     and pipeline_stages=1 preserves num_stages=1 so 1-stage cp.async stays active!
    art_w4_auto = backend.lower_from_joint_plan(
        raw_w4,
        ext_w4,
        JointPlan(
            "a100_w4a16_auto_sr_d1",
            dummy,
            {wf_eid: CarrierSpec(wf_eid, "RegDirect", "none", 1, "local.fragment", "none")},
            num_warps=4,
            topology="single_wg",
            pipeline_stages=1,
        ),
        enable_fast_subbyte_cast=True,
        out_idx=None,
    )
    assert art_w4_auto.tir_after["gemm_duality_applied"] is False
    assert art_w4_auto.tir_after["pipelined_loops"][0]["num_stages"] == 1
    assert "cp_async" in art_w4_auto.cuda_source.lower()

    # 3. FusedMoE (autonomous RS -> SS scope relocation + 3-stage cp.async)
    raw_moe = build_fusedmoe_shared_gate_up_prim_func(
        1024, 1024, 1024, block_token=64, block_dhidden=64, block_dexpert=64,
        num_stages=1, threads=128, input_in_fragment=True,
    )
    ext_moe = extract_tile_flow_from_prim_func(raw_moe)
    in_eid = ext_moe.buffer_to_edge_ids["input_buf"][0]
    art_moe = backend.lower_from_joint_plan(
        raw_moe,
        ext_moe,
        JointPlan(
            "a100_moe_rs_to_ss_d3",
            dummy,
            {in_eid: CarrierSpec(in_eid, "RingSMEM", "none", 3, "shared.dyn", "cp_async_ring", common_swizzle=(3, 3, 3))},
            num_warps=4,
            topology="single_wg",
            pipeline_stages=3,
        ),
        out_idx=None,
    )

    # 4. FP16 FlashAttention (64x64, d=2, single_wg) -> real sm_80 CUBIN
    raw_fa = build_official_fa3_fp16_prim_func(
        1, 8, 512, 128, is_causal=False, block_M=64, block_N=64, num_stages=2, threads=128
    )
    ext_fa = extract_tile_flow_from_prim_func(raw_fa)
    art_fa = backend.lower_from_joint_plan(
        raw_fa,
        ext_fa,
        JointPlan("a100_fa_fp16_d2", dummy, {}, num_warps=4, topology="single_wg", pipeline_stages=2),
        out_idx=None,
    )

    # 5. Graceful degradation guard: even if a caller passes a Hopper ws_2cons + async_wg plan
    # to an sm_80 backend, Backend A must suppress WS/setmaxnreg/PostWS and still emit valid sm_80 code!
    art_guard = backend.lower_from_joint_plan(
        raw_gemm,
        ext_gemm,
        JointPlan(
            "a100_ws_degraded_guard",
            dummy,
            {},
            num_warps=12,
            topology="ws_2cons",
            pipeline_stages=3,
            post_ws_schedule="async_wg",
        ),
        ws_producer_reg=24,
        ws_consumer_reg=240,
        out_idx=None,
    )
    assert art_guard.pass_configs["tl.disable_warp_specialized"] is True

    items = []
    for name, art, nw in [
        ("a100_gemm_d3", art_gemm, 4),
        ("a100_w4a16_native_sr_d3", art_w4_sr, 4),
        ("a100_w4a16_dual_rs_d3", art_w4, 4),
        ("a100_moe_rs_to_ss_d3", art_moe, 4),
        ("a100_fa_fp16_d2", art_fa, 4),
        ("a100_ws_degraded_guard", art_guard, 4),
    ]:
        low = art.cuda_source.lower()
        assert "wgmma" not in low, f"Hopper WGMMA leaked into {name} sm_80 source"
        assert "setmaxnreg" not in low, f"Hopper setmaxnreg leaked into {name} sm_80 source"
        assert "warpgroup_reg" not in low, f"Hopper warpgroup_reg leaked into {name} sm_80 source"
        assert "warpgroup_wait" not in low, f"Hopper warpgroup_wait leaked into {name} sm_80 source"
        assert "cp_async" in low, f"Expected Ampere cp.async pipeline in {name} sm_80 source"
        assert art.dyn_smem_bytes <= DEFAULT_AMPERE_SPEC.c_smem_bytes
        items.append(
            PtxasCompileItem(
                plan_id=name,
                cuda_source=art.cuda_source,
                num_warps=nw,
                dyn_smem_bytes=art.dyn_smem_bytes,
                use_tilelang_includes=True,
            )
        )

    ledgers = gate.evaluate_batch(items)
    for lg in ledgers:
        assert lg.compile_ok, f"nvcc -arch=sm_80 failed for {lg.plan_id}: {lg.reject_reason}"
        assert lg.regs_per_thread > 0
        assert lg.actual_cta_per_sm >= 1, f"Zero CTA/SM on A100 for {lg.plan_id}"
        assert lg.total_smem_bytes <= DEFAULT_AMPERE_SPEC.c_smem_bytes


def test_backend_ptx_direct_real_sm80_assembly() -> None:
    """Verify standalone Backend B emits .version 8.0 / .target sm_80 and assembles via ptxas -arch=sm_80."""
    ptx_b = PtxDirectBackendB(arch="sm_80")
    assert ptx_b.arch == "sm_80"
    a_mat = F2Matrix.identity(8)
    ptx_src = ptx_b.emit_4bit_repack_ptx(k_total=64, n_total=64, a_matrix=a_mat)
    assert ".version 8.0" in ptx_src
    assert ".target sm_80" in ptx_src
    art = ptx_b.assemble_ptx(ptx_src, kernel_name="laypipe_ptx_repack_4bit")
    assert art.assemble_ok, f"ptxas -arch=sm_80 failed: {art.ptxas_log}"
    assert art.cubin_bytes > 0
    assert art.regs_per_thread > 0
