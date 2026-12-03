cmake_minimum_required(VERSION 3.26)
project(LAYPIPE LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(TILELANG_ROOT "" CACHE PATH "Path to clean upstream TileLang root (or set TILELANG_ROOT env var)")

if(NOT TILELANG_ROOT AND DEFINED ENV{TILELANG_ROOT})
  set(TILELANG_ROOT "$ENV{TILELANG_ROOT}")
endif()

if(NOT TILELANG_ROOT)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_FOUND)
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -c "import pathlib, tilelang; print(pathlib.Path(tilelang.__file__).resolve().parent.parent)"
      OUTPUT_VARIABLE _DETECTED_TILELANG_ROOT
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(_DETECTED_TILELANG_ROOT AND EXISTS "${_DETECTED_TILELANG_ROOT}/src")
      set(TILELANG_ROOT "${_DETECTED_TILELANG_ROOT}")
    endif()
  endif()
endif()

if(NOT TILELANG_ROOT AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../tilelang/build/lib/libtilelang.so")
  get_filename_component(TILELANG_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../tilelang" ABSOLUTE)
endif()

if(EXISTS "${TILELANG_ROOT}/build/lib/libtilelang.so")
  set(TILELANG_BUILD_LIB "${TILELANG_ROOT}/build/lib")
elseif(EXISTS "${TILELANG_ROOT}/tilelang/lib/libtilelang.so")
  set(TILELANG_BUILD_LIB "${TILELANG_ROOT}/tilelang/lib")
else()
  set(TILELANG_BUILD_LIB "${TILELANG_ROOT}/build/lib")
endif()

if(NOT EXISTS "${TILELANG_BUILD_LIB}/libtilelang.so")
  message(FATAL_ERROR
    "Could not find libtilelang.so under '${TILELANG_BUILD_LIB}'. "
    "Build upstream TileLang from source first and pass -DTILELANG_ROOT=/path/to/tilelang "
    "or export TILELANG_ROOT=/path/to/tilelang.")
endif()
message(STATUS "LayPipe using TILELANG_ROOT=${TILELANG_ROOT}")
message(STATUS "LayPipe using TILELANG_BUILD_LIB=${TILELANG_BUILD_LIB}")

set(LAYPIPE_TVM_FFI_INCLUDES
  "${TILELANG_ROOT}/3rdparty/tvm/3rdparty/tvm-ffi/include"
  "${TILELANG_ROOT}/3rdparty/tvm/3rdparty/tvm-ffi/3rdparty/dlpack/include"
)

# 1. Pure C++17 core: F2 algebra & pruning primitives (no dependency on libtilelang).
# Intentionally omit linking libtvm_ffi.so directly so dlopen binds into the single
# RTLD_GLOBAL libtvm_ffi.so loaded by Python `import tvm_ffi`.
add_library(laypipe_core SHARED
  csrc/algebra/f2_matrix.cc
  csrc/algebra/copy_analyzer.cc
  csrc/pruning/maxplus_mcm.cc
)
target_include_directories(laypipe_core PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
  ${LAYPIPE_TVM_FFI_INCLUDES}
)
set_target_properties(laypipe_core PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

# 2. Zero-intrusion TileLang deterministic pass plugin.
add_library(laypipe_tilelang SHARED
  csrc/tilelang_passes/plugin_init.cc
  csrc/tilelang_passes/deterministic_lower.cc
  csrc/tilelang_passes/flow_extractor.cc
)
target_include_directories(laypipe_tilelang PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
  "${TILELANG_ROOT}/src"
  "${TILELANG_ROOT}/3rdparty/tvm/include"
  "${TILELANG_ROOT}/3rdparty/tvm/src"
  ${LAYPIPE_TVM_FFI_INCLUDES}
)
target_compile_definitions(laypipe_tilelang PRIVATE
  "DMLC_USE_LOGGING_LIBRARY=<tvm/runtime/logging.h>"
  "TVM_LOG_CUSTOMIZE=1"
)
target_link_libraries(laypipe_tilelang PRIVATE
  laypipe_core
  "${TILELANG_BUILD_LIB}/libtilelang.so"
  "${TILELANG_BUILD_LIB}/libtvm_compiler.so"
  "${TILELANG_BUILD_LIB}/libtvm_runtime.so"
)
set_target_properties(laypipe_tilelang PROPERTIES
  BUILD_RPATH "$ORIGIN:${TILELANG_BUILD_LIB}"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)
