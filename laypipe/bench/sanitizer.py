"""NVIDIA compute-sanitizer memory & race audit wrapper for LayPipe GPU kernels."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True, slots=True)
class SanitizerAuditResult:
    """Structured result from an isolated `compute-sanitizer` GPU audit run."""

    tool: str
    passed: bool
    error_count: int
    return_code: int
    elapsed_s: float
    command: tuple[str, ...]
    summary_line: str
    raw_output: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["command"] = list(self.command)
        return d


_RE_ERROR_SUMMARY = re.compile(r"ERROR SUMMARY:\s*(\d+)\s+error")


def find_compute_sanitizer() -> str:
    found = shutil.which("compute-sanitizer")
    if found:
        return found
    for prefix in (os.environ.get("CUDA_HOME", ""), "/usr/local/cuda"):
        if prefix:
            cand = os.path.join(prefix, "bin", "compute-sanitizer")
            if os.path.isfile(cand):
                return cand
    raise FileNotFoundError("Could not find `compute-sanitizer` in PATH or /usr/local/cuda/bin")


def parse_sanitizer_output(output: str) -> tuple[int, str]:
    """Extract (error_count, summary_line) from compute-sanitizer stdout/stderr."""
    error_count = -1
    summary_line = ""
    for line in output.splitlines():
        m = _RE_ERROR_SUMMARY.search(line)
        if m:
            error_count = int(m.group(1))
            summary_line = line.strip()
    return error_count, summary_line


def run_compute_sanitizer(
    target_cmd: Sequence[str],
    *,
    tool: str = "memcheck",
    timeout_sec: float = 180.0,
    env_overrides: Mapping[str, str] | None = None,
    extra_sanitizer_flags: Sequence[str] = (),
) -> SanitizerAuditResult:
    """Run an isolated command under NVIDIA `compute-sanitizer --tool <tool>`."""
    if tool not in ("memcheck", "racecheck", "initcheck", "synccheck"):
        raise ValueError(f"Unsupported compute-sanitizer tool: {tool}")

    san_bin = find_compute_sanitizer()
    cmd = [
        san_bin,
        "--tool",
        tool,
        "--error-exitcode",
        "1",
        *extra_sanitizer_flags,
        *target_cmd,
    ]
    env = dict(os.environ)
    if env_overrides:
        env.update(env_overrides)

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_sec,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - t0
        return SanitizerAuditResult(
            tool=tool,
            passed=False,
            error_count=-1,
            return_code=-1,
            elapsed_s=elapsed,
            command=tuple(cmd),
            summary_line=f"TIMEOUT after {timeout_sec}s",
            raw_output=str(exc.output or ""),
        )

    elapsed = time.perf_counter() - t0
    out = proc.stdout or ""
    err_cnt, summary_line = parse_sanitizer_output(out)
    passed = proc.returncode == 0 and err_cnt == 0
    return SanitizerAuditResult(
        tool=tool,
        passed=passed,
        error_count=err_cnt,
        return_code=proc.returncode,
        elapsed_s=elapsed,
        command=tuple(cmd),
        summary_line=summary_line,
        raw_output=out,
    )


def audit_python_script(
    script_path: str,
    *,
    script_args: Sequence[str] = (),
    tool: str = "memcheck",
    timeout_sec: float = 180.0,
    env_overrides: Mapping[str, str] | None = None,
) -> SanitizerAuditResult:
    """Run a Python GPU test script under compute-sanitizer with the active interpreter."""
    target_cmd = [sys.executable, str(script_path), *script_args]
    return run_compute_sanitizer(
        target_cmd,
        tool=tool,
        timeout_sec=timeout_sec,
        env_overrides=env_overrides,
    )
