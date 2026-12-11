"""Backend C: Deterministic Triton Lowering & Real-Time PTX/async_cp Inspection Driver.

Translates a single committed optimal ternary decision (u*, L*, P*) from Stage 3 into
a deterministic Triton compilation with exact `(tile_shape, num_warps, num_stages, stop_mode)`,
extracting live `(regs, spills, smem, actual_cta_per_sm, async_cp_count, shfl_inst_count)`
directly from Triton's compiled PTX via `inspect_triton_compiled_ledger`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from laypipe.ir import JointPlan
from laypipe.schedule.verifier import GpuHardwareSpec, get_hardware_spec
from laypipe.tuner.ptxas_gate import PtxasResourceLedger, inspect_triton_compiled_ledger


@dataclass(frozen=True, slots=True)
class LoweredTritonArtifact:
    """Result of one-shot deterministic Triton compilation for a committed JointPlan."""

    plan_fingerprint: str
    stop_mode: str
    tile_shape: tuple[int, ...]
    num_warps: int
    num_stages: int
    compiled_kernel: Any
    ledger: PtxasResourceLedger
    ttir_source: str = ""
    ptx_source: str = ""


def resolve_triton_stop_mode(plan: JointPlan) -> str:
    """Map Stage 2/3 JointPlan carrier decisions deterministically to Triton lowering mode."""
    stops = {cs.stop_point for cs in plan.carriers.values()}
    kinds = {cs.carrier_kind for cs in plan.carriers.values()}
    if "DecoupledFanOut" in kinds or "fanout_decouple" in stops:
        return "decoupled_fanout"
    if "FiltrationSHFL" in kinds or "stop1c_filtration_shfl" in stops:
        return "filtration_shfl"
    if "stop2_prepack_hbm" in stops:
        return "prop_hbm"
    if "stop1a_s2r" in stops:
        return "prop_smem"
    return "native"


class TritonBackendC:
    """Deterministic one-shot Triton lowering & PTX/async_cp telemetry backend."""

    def __init__(self, arch: str = "auto", hw: GpuHardwareSpec | None = None) -> None:
        self.hw = hw if hw is not None else get_hardware_spec(arch)
        self.arch = self.hw.arch

    def compile_jit_with_plan(
        self,
        jit_kernel: Any,
        *,
        plan: JointPlan,
        signature: Mapping[str, str],
        constexprs: Mapping[str, Any] | None = None,
        stop_mode: str | None = None,
    ) -> LoweredTritonArtifact:
        """Deterministically compile a Triton `@triton.jit` kernel using exact `(u*, L*, P*)`."""
        import triton
        from triton.compiler import ASTSource

        resolved_mode = stop_mode or resolve_triton_stop_mode(plan)
        consts = dict(constexprs or {})
        if len(plan.tile_shape) >= 2:
            consts.setdefault("BLOCK_M", int(plan.tile_shape[0]))
            consts.setdefault("BLOCK_N", int(plan.tile_shape[1]))
        if len(plan.tile_shape) >= 3:
            consts.setdefault("BLOCK_K", int(plan.tile_shape[2]))

        src = ASTSource(fn=jit_kernel, signature=dict(signature), constexprs=consts)
        compiled = triton.compile(
            src,
            options={
                "num_warps": max(1, int(plan.num_warps)),
                "num_stages": max(1, int(plan.pipeline_stages)),
            },
        )
        ledger = inspect_triton_compiled_ledger(
            compiled,
            plan_id=plan.plan_tag or plan.fingerprint(self.arch)[:12],
            num_warps=max(1, int(plan.num_warps)),
            hw=self.hw,
        )
        asm = getattr(compiled, "asm", {}) or {}
        return LoweredTritonArtifact(
            plan_fingerprint=plan.fingerprint(self.arch),
            stop_mode=resolved_mode,
            tile_shape=tuple(plan.tile_shape),
            num_warps=max(1, int(plan.num_warps)),
            num_stages=max(1, int(plan.pipeline_stages)),
            compiled_kernel=compiled,
            ledger=ledger,
            ttir_source=str(asm.get("ttir", "") or ""),
            ptx_source=str(asm.get("ptx", "") or ""),
        )

    def lower_from_joint_plan(
        self,
        kernel_dispatch: Mapping[str, Any] | Callable[[str], Any],
        *,
        plan: JointPlan,
        signature: Mapping[str, str],
        constexprs: Mapping[str, Any] | None = None,
    ) -> LoweredTritonArtifact:
        """Dispatch `plan`'s Stage-2 stop mode onto its matching Triton kernel template and compile once."""
        mode = resolve_triton_stop_mode(plan)
        if callable(kernel_dispatch):
            jit_fn = kernel_dispatch(mode)
        else:
            jit_fn = kernel_dispatch.get(mode) or kernel_dispatch.get("native") or next(iter(kernel_dispatch.values()))
        return self.compile_jit_with_plan(
            jit_fn,
            plan=plan,
            signature=signature,
            constexprs=constexprs,
            stop_mode=mode,
        )
