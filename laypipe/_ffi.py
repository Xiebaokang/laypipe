"""Lazy FFI loader for LayPipe C++ core and TileLang plugin shared libraries."""

from __future__ import annotations

import ctypes
from pathlib import Path

_CORE_LIB: ctypes.CDLL | None = None
_TILELANG_PLUGIN_LIB: ctypes.CDLL | None = None


def _build_lib_dir() -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root / "build" / "lib"


def load_core() -> bool:
    """Load liblaypipe_core.so into the active tvm_ffi global registry."""
    global _CORE_LIB
    if _CORE_LIB is not None:
        return True

    import tvm_ffi  # noqa: F401  # Ensures RTLD_GLOBAL libtvm_ffi.so is loaded first.

    lib_path = _build_lib_dir() / "liblaypipe_core.so"
    if not lib_path.is_file():
        raise FileNotFoundError(
            f"Missing {lib_path}. Build LayPipe C++ core first with CMake + Ninja."
        )
    _CORE_LIB = ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
    return True


def load_tilelang_plugin() -> bool:
    """Load liblaypipe_tilelang.so against the already-loaded TileLang runtime."""
    global _TILELANG_PLUGIN_LIB
    if _TILELANG_PLUGIN_LIB is not None:
        return True

    load_core()
    import tilelang  # noqa: F401  # Ensures libtilelang.so / libtvm_*.so are loaded.
    from tilelang import tvm as _tvm

    # Mark tirx.reinterpret vectorizable so TileLang VectorizeLoop emits packed
    # half2/uint16x2 SIMD instructions for FastSubByteCast without vec=2 warnings
    # (zero upstream TileLang edits; CodeGenCUDA already supports vector reinterpret).
    if not _tvm.ir.Op.get("tirx.reinterpret").get_attr("TVectorizable"):
        _tvm.ir.register_op_attr("tirx.reinterpret", "TVectorizable", True, level=10)

    lib_path = _build_lib_dir() / "liblaypipe_tilelang.so"
    if not lib_path.is_file():
        raise FileNotFoundError(
            f"Missing {lib_path}. Build LayPipe C++ plugin first with CMake + Ninja."
        )
    _TILELANG_PLUGIN_LIB = ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
    return True
