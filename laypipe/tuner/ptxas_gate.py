"""Stage 2: ptxas-First multi-fidelity parallel compilation resource gate.

Compiles candidate CUDA sources to CUBIN via `nvcc -cubin -arch=<arch> --ptxas-options=-v`
and verifies with `cuobjdump --dump-resource-usage` using zero GPU execution time,
extracting exact (REG, STACK, SPILL, SMEM, ActualCTA/SM) ledgers before benchmarking.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Sequence

from laypipe.schedule.verifier import (
    DEFAULT_HOPPER_SPEC,
    HopperHardwareSpec,
    detect_gpu_arch,
    get_hardware_spec,
)


@dataclass(frozen=True, slots=True)
class PtxasCompileItem:
    """One CUDA source candidate submitted to the ptxas-First gate."""

    plan_id: str
    cuda_source: str
    num_warps: int = 8
    dyn_smem_bytes: int = 0
    est_cta_per_sm: int = 1
    use_tilelang_includes: bool = True
    extra_nvcc_flags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PtxasGatePolicy:
    """Hard resource thresholds enforced by the ptxas-First gate."""

    arch: str = "auto"
    max_stack_bytes: int = 256
    max_spill_bytes: int = 0
    min_cta_per_sm: int = 1
    reject_cta_drop_vs_est: bool = False
    timeout_sec: float = 60.0
    max_workers: int = 4
    verify_with_cuobjdump: bool = True


@dataclass(frozen=True, slots=True)
class PtxasResourceLedger:
    """Exact hardware resource ledger extracted directly from nvcc/ptxas & cuobjdump."""

    plan_id: str
    compile_ok: bool
    kernel_name: str
    regs_per_thread: int
    regs_aligned: int
    stack_frame_bytes: int
    spill_stores_bytes: int
    spill_loads_bytes: int
    static_smem_bytes: int
    dyn_smem_bytes: int
    total_smem_bytes: int
    cmem_bytes: int
    actual_cta_per_sm: int
    passed_gate: bool
    reject_reason: str
    compile_ms: float
    raw_ptxas_log: str = ""
    cuobjdump_summary: str = ""
    async_cp_count: int = 0
    shfl_inst_count: int = 0


_RE_ENTRY = re.compile(r"Compiling entry function '([^']+)'")
_RE_STACK_SPILL = re.compile(
    r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads"
)
_RE_USED_REGS = re.compile(r"Used\s+(\d+)\s+registers")
_RE_USED_SMEM = re.compile(r"(\d+)\s+bytes smem")
_RE_USED_CMEM = re.compile(r"(\d+)\s+bytes cmem\[\d+\]")
_RE_DYN_SMEM_ATTR = re.compile(
    r"cudaFuncAttributeMaxDynamicSharedMemorySize\s*,\s*(\d+)"
)
_RE_CUOBJ_FUNC = re.compile(r"Function\s+([^\s:]+):")
_RE_CUOBJ_REG = re.compile(r"REG:(\d+)")
_RE_CUOBJ_STACK = re.compile(r"STACK:(\d+)")
_RE_CUOBJ_SHARED = re.compile(r"SHARED:(\d+)")
_RE_ASYNC_INST = re.compile(r"\b(?:LDGSTS|UTMALDG|cp\.async(?:\.bulk)?)\b")
_RE_SHFL_INST = re.compile(r"\b(?:SHFL(?:\.[A-Z]+)?|shfl\.sync\.[a-z]+)\b")


def parse_sass_or_ptx_async_counts(text: str) -> tuple[int, int]:
    """Count real hardware async copy (LDGSTS / UTMALDG / cp.async) & SHFL instructions."""
    if not text:
        return 0, 0
    return len(_RE_ASYNC_INST.findall(text)), len(_RE_SHFL_INST.findall(text))


def inspect_triton_compiled_ledger(
    compiled_kernel: object,
    *,
    plan_id: str = "triton_plan",
    num_warps: int = 4,
    hw: HopperHardwareSpec = DEFAULT_HOPPER_SPEC,
) -> PtxasResourceLedger:
    """Extract real (regs, spills, smem, actual_cta_per_sm, async_cp, shfl) from a compiled Triton kernel."""
    # Triton 3.x lazily populates n_regs / n_spills when CUDA driver handles are initialized
    init_fn = getattr(compiled_kernel, "_init_handles", None)
    if callable(init_fn):
        try:
            init_fn()
        except Exception:
            pass

    meta = getattr(compiled_kernel, "metadata", None)
    regs = int(getattr(compiled_kernel, "n_regs", 0) or 0)
    spills = int(getattr(compiled_kernel, "n_spills", 0) or 0)
    smem = int(getattr(meta, "shared", 0) or 0) if meta is not None else 0
    asm = getattr(compiled_kernel, "asm", {}) or {}
    ptx = str(asm.get("ptx", "") or "")
    async_cnt, shfl_cnt = parse_sass_or_ptx_async_counts(ptx)

    # Fallback: if driver handle wasn't loaded (e.g. offline/no-context), inspect cubin via cuobjdump
    if regs == 0 and isinstance(asm.get("cubin"), (bytes, bytearray)):
        cuobj = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
        if os.path.isfile(cuobj):
            with tempfile.TemporaryDirectory(prefix="laypipe_triton_cubin_") as td:
                cpath = os.path.join(td, "k.cubin")
                with open(cpath, "wb") as f:
                    f.write(asm["cubin"])
                cp = subprocess.run(
                    [cuobj, "--dump-resource-usage", cpath],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=10.0,
                    check=False,
                )
                if cp.returncode == 0 and cp.stdout:
                    cparsed = parse_cuobjdump_resource_usage(cp.stdout)
                    regs = max(regs, int(cparsed["regs_per_thread"]))

    actual_cta, regs_aligned = compute_actual_cta_per_sm(regs, smem, num_warps, hw=hw)
    passed = actual_cta >= 1 and spills == 0
    reason = ""
    if actual_cta < 1:
        reason = f"ActualCTA/SM=0 (REG={regs}, SMEM={smem}B)"
    elif spills > 0:
        reason = f"SPILL={spills}"
    return PtxasResourceLedger(
        plan_id=plan_id,
        compile_ok=True,
        kernel_name=str(getattr(compiled_kernel, "name", plan_id)),
        regs_per_thread=regs,
        regs_aligned=regs_aligned,
        stack_frame_bytes=0,
        spill_stores_bytes=spills,
        spill_loads_bytes=spills,
        static_smem_bytes=0,
        dyn_smem_bytes=smem,
        total_smem_bytes=smem,
        cmem_bytes=0,
        actual_cta_per_sm=actual_cta,
        passed_gate=passed,
        reject_reason=reason,
        compile_ms=0.0,
        async_cp_count=async_cnt,
        shfl_inst_count=shfl_cnt,
    )


def parse_ptxas_verbose(log: str) -> dict[str, int | str]:
    """Parse nvcc --ptxas-options=-v output across entry kernels (taking worst-case entry)."""
    entry_names = _RE_ENTRY.findall(log)
    kernel_name = entry_names[-1] if entry_names else ""

    regs = 0
    for m in _RE_USED_REGS.finditer(log):
        regs = max(regs, int(m.group(1)))

    stack_bytes = 0
    spill_stores = 0
    spill_loads = 0
    for m in _RE_STACK_SPILL.finditer(log):
        stack_bytes = max(stack_bytes, int(m.group(1)))
        spill_stores = max(spill_stores, int(m.group(2)))
        spill_loads = max(spill_loads, int(m.group(3)))

    static_smem = 0
    for m in _RE_USED_SMEM.finditer(log):
        static_smem = max(static_smem, int(m.group(1)))

    cmem = 0
    for m in _RE_USED_CMEM.finditer(log):
        cmem = max(cmem, int(m.group(1)))

    return {
        "kernel_name": kernel_name,
        "regs_per_thread": regs,
        "stack_frame_bytes": stack_bytes,
        "spill_stores_bytes": spill_stores,
        "spill_loads_bytes": spill_loads,
        "static_smem_bytes": static_smem,
        "cmem_bytes": cmem,
    }


def parse_cuobjdump_resource_usage(log: str) -> dict[str, int | str]:
    """Parse `cuobjdump --dump-resource-usage <cubin>` output."""
    funcs = _RE_CUOBJ_FUNC.findall(log)
    kernel_name = funcs[-1] if funcs else ""
    regs = max((int(m.group(1)) for m in _RE_CUOBJ_REG.finditer(log)), default=0)
    stack = max((int(m.group(1)) for m in _RE_CUOBJ_STACK.finditer(log)), default=0)
    shared = max((int(m.group(1)) for m in _RE_CUOBJ_SHARED.finditer(log)), default=0)
    return {
        "kernel_name": kernel_name,
        "regs_per_thread": regs,
        "stack_frame_bytes": stack,
        "static_smem_bytes": shared,
    }


def detect_dyn_smem_from_source(cuda_source: str) -> int:
    """Detect explicit cudaFuncAttributeMaxDynamicSharedMemorySize hints in CUDA source."""
    return max((int(m.group(1)) for m in _RE_DYN_SMEM_ATTR.finditer(cuda_source)), default=0)


def compute_actual_cta_per_sm(
    regs_per_thread: int,
    total_smem_bytes: int,
    num_warps: int,
    hw: HopperHardwareSpec = DEFAULT_HOPPER_SPEC,
) -> tuple[int, int]:
    """Compute exact (actual_cta_per_sm, regs_aligned) on Hopper sm_90a."""
    if regs_per_thread > hw.max_regs_per_thread or total_smem_bytes > hw.c_smem_bytes:
        return 0, regs_per_thread
    num_warps = max(1, num_warps)
    cta_by_warps = hw.max_warps_per_sm // num_warps

    regs_aligned = (
        ((regs_per_thread + hw.reg_granularity - 1) // hw.reg_granularity) * hw.reg_granularity
        if regs_per_thread > 0
        else 0
    )
    if regs_aligned <= 0:
        cta_by_reg = cta_by_warps
    else:
        cta_total_regs = num_warps * hw.threads_per_warp * regs_aligned
        cta_by_reg = min(cta_by_warps, hw.rf_per_sm // cta_total_regs) if cta_total_regs <= hw.rf_per_sm else 0

    if total_smem_bytes <= 0:
        cta_by_smem = cta_by_warps
    else:
        cta_by_smem = min(cta_by_warps, hw.c_smem_bytes // total_smem_bytes)

    return min(cta_by_warps, cta_by_reg, cta_by_smem), regs_aligned


def _resolve_tilelang_include_flags() -> list[str]:
    """Retrieve TileLang + CUTLASS + CUDA include options without mutating TileLang."""
    try:
        from tilelang.contrib.nvcc import default_compile_options

        return list(default_compile_options())
    except Exception:
        flags = ["-std=c++20"]
        cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
        inc = os.path.join(cuda_home, "include")
        if os.path.isdir(inc):
            flags.append(f"-I{inc}")
        return flags


def _find_cuda_tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    for prefix in (os.environ.get("CUDA_HOME", ""), "/usr/local/cuda"):
        if prefix:
            cand = os.path.join(prefix, "bin", name)
            if os.path.isfile(cand):
                return cand
    raise FileNotFoundError(f"Could not find CUDA tool `{name}` in PATH or /usr/local/cuda/bin")


class PtxasFirstGate:
    """Parallel nvcc/ptxas + cuobjdump resource extractor and early rejection gate."""

    def __init__(
        self,
        policy: PtxasGatePolicy | None = None,
        hw: HopperHardwareSpec | None = None,
    ) -> None:
        raw_policy = policy or PtxasGatePolicy()
        raw_arch = raw_policy.arch.strip()
        resolved_arch = (
            detect_gpu_arch()
            if raw_arch.lower() in ("", "auto", "cuda")
            else raw_arch
        )
        self.policy = (
            dataclasses.replace(raw_policy, arch=resolved_arch)
            if resolved_arch != raw_policy.arch
            else raw_policy
        )
        self.hw = hw if hw is not None else get_hardware_spec(resolved_arch)
        self._nvcc_bin = _find_cuda_tool("nvcc")
        self._cuobjdump_bin = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
        self._tl_flags = _resolve_tilelang_include_flags()
        self._cache: dict[str, PtxasResourceLedger] = {}

    def _cache_key(self, item: PtxasCompileItem) -> str:
        h = hashlib.sha256()
        h.update(item.cuda_source.encode("utf-8"))
        h.update(f"|{self.policy.arch}|{item.use_tilelang_includes}|".encode("utf-8"))
        h.update(" ".join(item.extra_nvcc_flags).encode("utf-8"))
        return h.hexdigest()

    def _apply_policy(
        self,
        *,
        plan_id: str,
        item: PtxasCompileItem,
        raw_ledger: dict[str, int | str],
        compile_ms: float,
        raw_ptxas_log: str,
        cuobjdump_summary: str,
    ) -> PtxasResourceLedger:
        regs = int(raw_ledger["regs_per_thread"])
        stack = int(raw_ledger["stack_frame_bytes"])
        spill_st = int(raw_ledger["spill_stores_bytes"])
        spill_ld = int(raw_ledger["spill_loads_bytes"])
        static_smem = int(raw_ledger["static_smem_bytes"])
        cmem = int(raw_ledger["cmem_bytes"])
        detected_dyn = detect_dyn_smem_from_source(item.cuda_source)
        dyn_smem = max(int(item.dyn_smem_bytes), detected_dyn)
        total_smem = static_smem + dyn_smem

        actual_cta, regs_aligned = compute_actual_cta_per_sm(
            regs_per_thread=regs,
            total_smem_bytes=total_smem,
            num_warps=item.num_warps,
            hw=self.hw,
        )

        reasons: list[str] = []
        if stack > self.policy.max_stack_bytes:
            reasons.append(f"STACK={stack}B > max {self.policy.max_stack_bytes}B")
        total_spill = spill_st + spill_ld
        if total_spill > self.policy.max_spill_bytes:
            reasons.append(
                f"SPILL={total_spill}B (st={spill_st}, ld={spill_ld}) > max {self.policy.max_spill_bytes}B"
            )
        if actual_cta < self.policy.min_cta_per_sm:
            reasons.append(
                f"ActualCTA/SM={actual_cta} < min {self.policy.min_cta_per_sm} "
                f"(REG={regs}, SMEM={total_smem}B)"
            )
        if self.policy.reject_cta_drop_vs_est and actual_cta < item.est_cta_per_sm:
            reasons.append(
                f"Occupancy cliff drop: ActualCTA/SM={actual_cta} < est {item.est_cta_per_sm} "
                f"(REG={regs} -> aligned {regs_aligned})"
            )

        return PtxasResourceLedger(
            plan_id=plan_id,
            compile_ok=True,
            kernel_name=str(raw_ledger["kernel_name"]),
            regs_per_thread=regs,
            regs_aligned=regs_aligned,
            stack_frame_bytes=stack,
            spill_stores_bytes=spill_st,
            spill_loads_bytes=spill_ld,
            static_smem_bytes=static_smem,
            dyn_smem_bytes=dyn_smem,
            total_smem_bytes=total_smem,
            cmem_bytes=cmem,
            actual_cta_per_sm=actual_cta,
            passed_gate=len(reasons) == 0,
            reject_reason="; ".join(reasons),
            compile_ms=compile_ms,
            raw_ptxas_log=raw_ptxas_log,
            cuobjdump_summary=cuobjdump_summary,
            async_cp_count=int(raw_ledger.get("async_cp_count", 0)),
            shfl_inst_count=int(raw_ledger.get("shfl_inst_count", 0)),
        )

    def evaluate_one(self, item: PtxasCompileItem) -> PtxasResourceLedger:
        ckey = self._cache_key(item)
        cached = self._cache.get(ckey)
        if cached is not None and cached.compile_ok:
            # Re-apply policy in case num_warps/dyn_smem/est_cta differ for this plan_id
            return self._apply_policy(
                plan_id=item.plan_id,
                item=item,
                raw_ledger={
                    "kernel_name": cached.kernel_name,
                    "regs_per_thread": cached.regs_per_thread,
                    "stack_frame_bytes": cached.stack_frame_bytes,
                    "spill_stores_bytes": cached.spill_stores_bytes,
                    "spill_loads_bytes": cached.spill_loads_bytes,
                    "static_smem_bytes": cached.static_smem_bytes,
                    "cmem_bytes": cached.cmem_bytes,
                    "async_cp_count": cached.async_cp_count,
                    "shfl_inst_count": cached.shfl_inst_count,
                },
                compile_ms=0.0,
                raw_ptxas_log=cached.raw_ptxas_log,
                cuobjdump_summary=cached.cuobjdump_summary,
            )

        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="laypipe_ptxas_") as tmpdir:
            cu_path = os.path.join(tmpdir, "kernel.cu")
            cubin_path = os.path.join(tmpdir, "kernel.cubin")
            with open(cu_path, "w", encoding="utf-8") as f:
                f.write(item.cuda_source)

            cmd = [
                self._nvcc_bin,
                "--cubin",
                "-O3",
                f"-arch={self.policy.arch}",
                "--ptxas-options=-v",
            ]
            if item.use_tilelang_includes:
                cmd.extend(self._tl_flags)
            else:
                cmd.append("-std=c++17")
            if item.extra_nvcc_flags:
                cmd.extend(item.extra_nvcc_flags)
            cmd.extend(["-o", cubin_path, cu_path])

            try:
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=self.policy.timeout_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                elapsed = (time.perf_counter() - t0) * 1000.0
                return PtxasResourceLedger(
                    plan_id=item.plan_id,
                    compile_ok=False,
                    kernel_name="",
                    regs_per_thread=0,
                    regs_aligned=0,
                    stack_frame_bytes=0,
                    spill_stores_bytes=0,
                    spill_loads_bytes=0,
                    static_smem_bytes=0,
                    dyn_smem_bytes=item.dyn_smem_bytes,
                    total_smem_bytes=item.dyn_smem_bytes,
                    cmem_bytes=0,
                    actual_cta_per_sm=0,
                    passed_gate=False,
                    reject_reason=f"nvcc timeout after {self.policy.timeout_sec}s: {exc}",
                    compile_ms=elapsed,
                )

            ptxas_log = proc.stdout or ""
            if proc.returncode != 0 or not os.path.isfile(cubin_path):
                elapsed = (time.perf_counter() - t0) * 1000.0
                snippet = ptxas_log.strip()[-500:]
                return PtxasResourceLedger(
                    plan_id=item.plan_id,
                    compile_ok=False,
                    kernel_name="",
                    regs_per_thread=0,
                    regs_aligned=0,
                    stack_frame_bytes=0,
                    spill_stores_bytes=0,
                    spill_loads_bytes=0,
                    static_smem_bytes=0,
                    dyn_smem_bytes=item.dyn_smem_bytes,
                    total_smem_bytes=item.dyn_smem_bytes,
                    cmem_bytes=0,
                    actual_cta_per_sm=0,
                    passed_gate=False,
                    reject_reason=f"nvcc failed (rc={proc.returncode}): {snippet}",
                    compile_ms=elapsed,
                    raw_ptxas_log=ptxas_log,
                )

            parsed = parse_ptxas_verbose(ptxas_log)
            cuobj_out = ""
            if self.policy.verify_with_cuobjdump and os.path.isfile(self._cuobjdump_bin):
                cproc = subprocess.run(
                    [self._cuobjdump_bin, "--dump-resource-usage", cubin_path],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=15.0,
                    check=False,
                )
                if cproc.returncode == 0 and cproc.stdout:
                    cuobj_out = cproc.stdout.strip()
                    cparsed = parse_cuobjdump_resource_usage(cuobj_out)
                    parsed["regs_per_thread"] = max(
                        int(parsed["regs_per_thread"]), int(cparsed["regs_per_thread"])
                    )
                    parsed["stack_frame_bytes"] = max(
                        int(parsed["stack_frame_bytes"]), int(cparsed["stack_frame_bytes"])
                    )
                    parsed["static_smem_bytes"] = max(
                        int(parsed["static_smem_bytes"]), int(cparsed["static_smem_bytes"])
                    )
                    if not parsed["kernel_name"] and cparsed["kernel_name"]:
                        parsed["kernel_name"] = cparsed["kernel_name"]

                # Extract real hardware async_cp (LDGSTS/UTMALDG) & SHFL instruction counts from SASS
                sproc = subprocess.run(
                    [self._cuobjdump_bin, "--dump-sass", cubin_path],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=15.0,
                    check=False,
                )
                if sproc.returncode == 0 and sproc.stdout:
                    ac_cnt, sh_cnt = parse_sass_or_ptx_async_counts(sproc.stdout)
                    parsed["async_cp_count"] = ac_cnt
                    parsed["shfl_inst_count"] = sh_cnt
            if "async_cp_count" not in parsed:
                ac_cnt, sh_cnt = parse_sass_or_ptx_async_counts(item.cuda_source)
                parsed["async_cp_count"] = ac_cnt
                parsed["shfl_inst_count"] = sh_cnt

            elapsed = (time.perf_counter() - t0) * 1000.0
            ledger = self._apply_policy(
                plan_id=item.plan_id,
                item=item,
                raw_ledger=parsed,
                compile_ms=elapsed,
                raw_ptxas_log=ptxas_log,
                cuobjdump_summary=cuobj_out,
            )
            self._cache[ckey] = ledger
            return ledger

    def evaluate_batch(
        self, items: Sequence[PtxasCompileItem]
    ) -> list[PtxasResourceLedger]:
        """Compile & gate a batch of CUDA sources concurrently via ThreadPoolExecutor."""
        if not items:
            return []
        workers = max(1, min(self.policy.max_workers, len(items)))
        if workers == 1:
            return [self.evaluate_one(it) for it in items]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(self.evaluate_one, items))
