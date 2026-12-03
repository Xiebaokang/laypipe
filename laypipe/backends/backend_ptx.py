"""Backend B: Standalone zero-external-compiler PTX emitter & direct ptxas verifier (sm_90a / sm_80).

Emits bit-exact Hopper (sm_90a) or Ampere (sm_80) PTX directly from LayPipe's F2Matrix A_new^{-1}
with ZERO dependency on TileLang or Triton, compiling directly through `ptxas`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

from laypipe.algebra import F2Matrix
from laypipe.schedule.verifier import detect_gpu_arch
from laypipe.tuner.ptxas_gate import parse_ptxas_verbose


@dataclass(frozen=True, slots=True)
class PtxBackendArtifact:
    """Standalone Backend B compilation artifact directly assembled via ptxas."""

    kernel_name: str
    arch: str
    ptx_source: str
    assemble_ok: bool
    cubin_bytes: int
    regs_per_thread: int
    stack_frame_bytes: int
    ptxas_log: str


class PtxDirectBackendB:
    """Independent Backend B emitting direct sm_90a / sm_80 PTX from F2Matrix without TileLang/Triton."""

    def __init__(self, arch: str = "auto") -> None:
        raw_arch = arch.strip()
        self.arch = (
            detect_gpu_arch()
            if raw_arch.lower() in ("", "auto", "cuda")
            else raw_arch
        )
        ptxas = shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas"
        if not os.path.isfile(ptxas):
            raise FileNotFoundError("Could not find `ptxas` binary")
        self._ptxas_bin = ptxas

    def emit_4bit_repack_ptx(
        self,
        *,
        k_total: int,
        n_total: int,
        a_matrix: F2Matrix,
        kernel_name: str = "laypipe_ptx_repack_4bit",
    ) -> str:
        """Emit standalone sm_90a PTX for a 16x16 4-bit repack kernel directly from A_new^{-1}."""
        a_inv = a_matrix.inverse()
        if a_inv is None:
            raise ValueError("a_matrix must be invertible")
        if a_inv.num_rows != 8 or a_inv.num_cols != 8:
            raise ValueError("Standalone PTX 4-bit emitter currently expects 16x16 (8-bit) tiles")
        assert k_total % 16 == 0 and n_total % 16 == 0
        tn_num = n_total // 16
        n_half = n_total // 2
        inv_cols = tuple(a_inv.cols)

        ptx_version = "8.0" if self.arch.lower().startswith("sm_8") else "8.5"
        lines = [
            f".version {ptx_version}",
            f".target {self.arch}",
            ".address_size 64",
            "",
            f".visible .entry {kernel_name}(",
            f"    .param .u64 {kernel_name}_param_0,",
            f"    .param .u64 {kernel_name}_param_1",
            ")",
            "{",
            "    .reg .u32 %r<32>;",
            "    .reg .u64 %rd<12>;",
            "",
            f"    ld.param.u64 %rd0, [{kernel_name}_param_0];",
            f"    ld.param.u64 %rd1, [{kernel_name}_param_1];",
            "    mov.u32 %r0, %ctaid.x;   // tn",
            "    mov.u32 %r1, %ctaid.y;   // tk",
            "    mov.u32 %r2, %tid.x;     // lane in [0..31]",
            "    shl.b32 %r3, %r0, 4;     // tn * 16",
            "    shl.b32 %r4, %r1, 4;     // tk * 16",
            "    mov.u32 %r5, 0;          // acc = 0",
        ]

        # Fully unroll 8 nibbles per uint32 lane word directly from A_inv columns!
        for nib in range(8):
            lines.append(f"    // --- nibble {nib} ---")
            lines.append("    shl.b32 %r6, %r2, 3;")
            if nib > 0:
                lines.append(f"    or.b32 %r6, %r6, {nib};")
            lines.append("    mov.u32 %r7, 0;          // y = A_inv * phys")
            for c, mask in enumerate(inv_cols):
                if mask == 0:
                    continue
                if c == 0:
                    lines.append("    and.b32 %r8, %r6, 1;")
                else:
                    lines.append(f"    shr.u32 %r8, %r6, {c};")
                    lines.append("    and.b32 %r8, %r8, 1;")
                lines.append(f"    mul.lo.u32 %r9, %r8, {mask};")
                lines.append("    xor.b32 %r7, %r7, %r9;")
            lines.extend(
                [
                    "    and.b32 %r10, %r7, 15;   // kl",
                    "    shr.u32 %r11, %r7, 4;    // nl",
                    "    add.u32 %r12, %r4, %r10; // gk = tk*16 + kl",
                    "    add.u32 %r13, %r3, %r11; // gn = tn*16 + nl",
                    "    shr.u32 %r14, %r13, 1;   // gn >> 1",
                    f"    mad.lo.u32 %r15, %r12, {n_half}, %r14;",
                    "    cvt.u64.u32 %rd2, %r15;",
                    "    add.u64 %rd3, %rd0, %rd2;",
                    "    ld.global.u8 %r16, [%rd3];",
                    "    and.b32 %r17, %r11, 1;",
                    "    shl.b32 %r17, %r17, 2;",
                    "    shr.u32 %r18, %r16, %r17;",
                    "    and.b32 %r18, %r18, 15;",
                ]
            )
            if nib > 0:
                lines.append(f"    shl.b32 %r18, %r18, {nib * 4};")
            lines.append("    or.b32 %r5, %r5, %r18;")

        lines.extend(
            [
                f"    mad.lo.u32 %r20, %r1, {tn_num}, %r0;",
                "    shl.b32 %r20, %r20, 5;   // * 32 words/tile",
                "    add.u32 %r20, %r20, %r2;",
                "    shl.b32 %r20, %r20, 2;   // * 4 bytes",
                "    cvt.u64.u32 %rd4, %r20;",
                "    add.u64 %rd5, %rd1, %rd4;",
                "    st.global.u32 [%rd5], %r5;",
                "    ret;",
                "}",
            ]
        )
        return "\n".join(lines) + "\n"

    def assemble_ptx(self, ptx_source: str, kernel_name: str = "kernel") -> PtxBackendArtifact:
        """Assemble standalone PTX directly into Hopper sm_90a CUBIN via ptxas."""
        with tempfile.TemporaryDirectory(prefix="laypipe_ptx_b_") as tmpdir:
            ptx_path = os.path.join(tmpdir, "kernel.ptx")
            cubin_path = os.path.join(tmpdir, "kernel.cubin")
            with open(ptx_path, "w", encoding="utf-8") as f:
                f.write(ptx_source)
            proc = subprocess.run(
                [self._ptxas_bin, f"-arch={self.arch}", "-O3", "-v", "-o", cubin_path, ptx_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=30.0,
                check=False,
            )
            log = proc.stdout or ""
            ok = proc.returncode == 0 and os.path.isfile(cubin_path)
            cubin_sz = os.path.getsize(cubin_path) if ok else 0
            parsed = parse_ptxas_verbose(log) if ok else {}
            return PtxBackendArtifact(
                kernel_name=kernel_name,
                arch=self.arch,
                ptx_source=ptx_source,
                assemble_ok=ok,
                cubin_bytes=cubin_sz,
                regs_per_thread=int(parsed.get("regs_per_thread", 0)),
                stack_frame_bytes=int(parsed.get("stack_frame_bytes", 0)),
                ptxas_log=log,
            )
