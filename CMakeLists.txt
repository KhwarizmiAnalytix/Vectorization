# SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

# Standalone Vectorization; reusable through add_subdirectory or FetchContent.
cmake_minimum_required(VERSION 3.22)
cmake_policy(SET CMP0069 NEW)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(Vectorization VERSION 1.0.0 LANGUAGES CXX C)
  include(CTest)
  enable_testing()
  option(BUILD_SHARED_LIBS "Build shared libraries" ON)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
  set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
endif()
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/Cmake/tools"
     "${CMAKE_CURRENT_SOURCE_DIR}/Cmake/flags"
)
include("${CMAKE_CURRENT_SOURCE_DIR}/ThirdParty/CMakeLists.txt")
# Choose the C++ runtime before any dependency is added, so all inherit it.
include(cxx_runtime)

# Default CPU backend (host-aware): x86_64 -> avx2, aarch64 -> neon, else -> no
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _xsigma_root_proc)
if(_xsigma_root_proc MATCHES "^(x86_64|amd64|i686|i386)$")
  set(_xsigma_default_cpu_backend "avx2")
elseif(_xsigma_root_proc MATCHES "^(aarch64|arm64)$")
  set(_xsigma_default_cpu_backend "neon")
else()
  set(_xsigma_default_cpu_backend "no")
endif()

set(VECTORIZATION_CPU_BACKEND "${_xsigma_default_cpu_backend}"
    CACHE STRING "CPU SIMD backend: no, sse, avx, avx2, avx512, neon, sve"
)
set(VECTORIZATION_GPU_BACKEND "none" CACHE STRING "GPU backend: none, cuda, hip, metal")

# =============================================================================
# Vectorization — CMakeLists.txt
#
# Provides the Vectorization library: simd<T> register abstractions, expression templates, and
# architecture-specific kernels for SSE, AVX, AVX2, AVX-512, NEON, and SVE, plus CUDA/HIP/Metal eval.
#
# VECTORIZATION_CPU_BACKEND (cache: no|sse|avx|avx2|avx512|neon|sve) selects the CPU SIMD backend.
# VECTORIZATION_GPU_BACKEND (cache: none|cuda|hip|metal) selects the GPU backend (independent of CPU type).
# Both can be active simultaneously — e.g. CPU_TYPE=avx2 + GPU_TYPE=cuda.
#
# C++ preprocessor defines: sse → HAS_SSE=1; avx/avx2 → HAS_AVX=1; avx2 → HAS_AVX2=1;
# avx512 → HAS_AVX512=1; cuda → HAS_CUDA=1; hip → HAS_HIP=1; metal → HAS_METAL=1.
# VECTORIZATION_HAS_GTEST=1/0  — Google Test available to Vectorization tests
# =============================================================================

# =============================================================================
# SECTION 1 — Cache
# options (VECTORIZATION_CPU_BACKEND, VECTORIZATION_GPU_BACKEND, tooling) and backend selectors
#
# include(utils) runs compiler feature checks (SIMD flags, exception_ptr); results are published to
# CACHE for Core (VECTORIZATION_COMPILER_FLAGS, PROJECT_*).
#
# VECTORIZATION_CPU_BACKEND selects the CPU SIMD backend (one of: no, sse, avx, avx2, avx512, neon, sve).
# VECTORIZATION_GPU_BACKEND selects the GPU backend (one of: none, cuda, hip, metal).
# Both flags are independent — you can combine any CPU backend with any GPU backend.
# =============================================================================
set_property(
  CACHE VECTORIZATION_CPU_BACKEND
  PROPERTY STRINGS
           no
           sse
           avx
           avx2
           avx512
           neon
           sve
)
if(NOT VECTORIZATION_CPU_BACKEND MATCHES "^(no|sse|avx|avx2|avx512|neon|sve)$")
  message(
    FATAL_ERROR
      "VECTORIZATION_CPU_BACKEND must be one of: no, sse, avx, avx2, avx512, neon, sve (got '${VECTORIZATION_CPU_BACKEND}')"
  )
endif()

# GPU backend. Can be set from the command line: -DVECTORIZATION_GPU_BACKEND=cuda|hip|metal|none
set(VECTORIZATION_GPU_BACKEND "none" CACHE STRING
                                           "GPU backend for Vectorization: none, cuda, hip, metal"
)
set_property(CACHE VECTORIZATION_GPU_BACKEND PROPERTY STRINGS none cuda hip metal)
if(NOT VECTORIZATION_GPU_BACKEND MATCHES "^(none|cuda|hip|metal)$")
  message(
    FATAL_ERROR
      "VECTORIZATION_GPU_BACKEND must be one of: none, cuda, hip, metal (got '${VECTORIZATION_GPU_BACKEND}')"
  )
endif()
if(VECTORIZATION_GPU_BACKEND STREQUAL "metal" AND NOT APPLE)
  message(FATAL_ERROR "VECTORIZATION_GPU_BACKEND=metal is only supported on Apple platforms.")
endif()

include(lto)
xsigma_lto_compute_default(_lto_default PROFILE PERFORMANCE)
set(VECTORIZATION_LTO_MODE "${_lto_default}"
    CACHE STRING "LTO mode for Vectorization: off | thin | full | ipo | auto"
)
set_property(CACHE VECTORIZATION_LTO_MODE PROPERTY STRINGS off thin full ipo auto)
option(VECTORIZATION_ENABLE_COVERAGE "Enable coverage instrumentation for Vectorization" OFF)
option(VECTORIZATION_ENABLE_TESTING "Build Vectorization test suite" ON)
option(VECTORIZATION_ENABLE_BENCHMARK "Enable Google Benchmark for Vectorization" ON)

# Clang/GCC: append -march=native for extra instruction scheduling / tuning on the build host.
# Improves runtime on this machine; the binary may not run on older CPUs. MSVC ignores this (no flag
# added).
option(USE_NATIVE_ARCH "Prefer host CPU instruction tuning (-march=native, Clang/GCC only)" OFF)

# Public feature flags; Cmake/dependencies.cmake forwards each one to its owner.
option(VECTORIZATION_ENABLE_SVML
       "Require Intel SVML through Scalars (auto-enabled on x86 when supported and SLEEF is off)"
       OFF
)
option(VECTORIZATION_ENABLE_SLEEF "Enable SLEEF through Scalars" OFF)
option(VECTORIZATION_ENABLE_ACCELERATE "Enable Apple Accelerate through Scalars" OFF)
option(VECTORIZATION_ENABLE_MKL "Enable MKL tensor comparison tests and benchmarks" OFF)
option(VECTORIZATION_ENABLE_BLAS
       "Enable a vendor-neutral CBLAS/LAPACKE backend through LinearAlgebra" OFF
)
option(VECTORIZATION_ENABLE_BLIS "Enable BLIS as the CBLAS/LAPACKE provider through LinearAlgebra"
       OFF
)
option(
  VECTORIZATION_ENABLE_LU_PIVOTING
  "Partial pivoting in LinearAlgebra's NATIVE LU (BLAS/MKL always pivot); OFF is numerically unstable"
  ON
)
option(VECTORIZATION_ENABLE_MIMALLOC "Enable Memory's mimalloc allocator" ON)
option(VECTORIZATION_ENABLE_MIMALLOC_STATS "Enable mimalloc allocation statistics" OFF)
option(VECTORIZATION_ENABLE_NUMA "Enable Memory's NUMA allocation support" OFF)
option(VECTORIZATION_ENABLE_MEMKIND "Enable Memory's memkind allocator" OFF)
option(VECTORIZATION_ENABLE_TBB "Enable Memory's TBB allocator" OFF)
option(VECTORIZATION_ENABLE_MAGICENUM "Enable Logging's magic_enum support" OFF)
option(VECTORIZATION_ENABLE_PORTABLE_FLOAT_FORMAT "Enable Logging's portable float formatter" OFF)
option(VECTORIZATION_ENABLE_PARALLEL
       "Enable Parallel SMP backend (parallel_tools) for tensor evaluation" OFF
)

# LibTorch (PyTorch C++ frontend) comparison tests/benchmarks — auto-probed via
# CMAKE_PREFIX_PATH when enabled. Off by default so a plain configure never pays the
# find_package(Torch) cost or fails when no LibTorch install is present.
option(VECTORIZATION_ENABLE_LIBTORCH
       "Enable LibTorch (PyTorch C++) comparison tests and benchmarks" OFF
)

option(VECTORIZATION_ENABLE_ICECC "Use Icecream distributed compiler for Vectorization" OFF)
mark_as_advanced(VECTORIZATION_ENABLE_ICECC)
option(VECTORIZATION_ENABLE_CACHE "Enable compiler caching for the Vectorization target" ON)
mark_as_advanced(VECTORIZATION_ENABLE_CACHE)
option(VECTORIZATION_ENABLE_CLANGTIDY "Enable clang-tidy static analysis for Vectorization" OFF)
mark_as_advanced(VECTORIZATION_ENABLE_CLANGTIDY)
option(VECTORIZATION_ENABLE_FIX "Enable clang-tidy fix options for Vectorization" OFF)
mark_as_advanced(VECTORIZATION_ENABLE_FIX)
option(VECTORIZATION_ENABLE_IWYU "Enable include-what-you-use analysis for Vectorization" OFF)
mark_as_advanced(VECTORIZATION_ENABLE_IWYU)
option(VECTORIZATION_ENABLE_SANITIZER "Build Vectorization with sanitizer support (Clang/GCC only)"
       OFF
)
set(VECTORIZATION_SANITIZER_TYPE "address"
    CACHE STRING
          "Sanitizer type for Vectorization. Options: address, undefined, thread, memory, leak"
)
set_property(
  CACHE VECTORIZATION_SANITIZER_TYPE PROPERTY STRINGS address undefined thread memory leak
)
mark_as_advanced(VECTORIZATION_ENABLE_SANITIZER VECTORIZATION_SANITIZER_TYPE)
option(VECTORIZATION_ENABLE_SPELL "Enable check-only spell checking for Vectorization" OFF)
mark_as_advanced(VECTORIZATION_ENABLE_SPELL)
option(VECTORIZATION_ENABLE_VALGRIND "Execute Vectorization test suite with Valgrind" OFF)
mark_as_advanced(VECTORIZATION_ENABLE_VALGRIND)
set(VECTORIZATION_LINKER_CHOICE "default"
    CACHE STRING "Linker for Vectorization: default, lld, mold, gold, lld-link"
)
set_property(CACHE VECTORIZATION_LINKER_CHOICE PROPERTY STRINGS default lld mold gold lld-link)
mark_as_advanced(VECTORIZATION_LINKER_CHOICE)
set(VECTORIZATION_CACHE_BACKEND "none"
    CACHE STRING
          "Compiler cache backend for Vectorization. Options: none, ccache, sccache, buildcache"
)
set_property(CACHE VECTORIZATION_CACHE_BACKEND PROPERTY STRINGS none ccache sccache buildcache)
mark_as_advanced(VECTORIZATION_CACHE_BACKEND)
set(VECTORIZATION_CXX_STANDARD "20" CACHE STRING
                                          "C++ standard for Vectorization. Options: 20 23"
)
set_property(CACHE VECTORIZATION_CXX_STANDARD PROPERTY STRINGS 20 23)
if(NOT VECTORIZATION_CXX_STANDARD MATCHES "^(20|23)$")
  message(FATAL_ERROR "VECTORIZATION_CXX_STANDARD must be one of: 20 23")
endif()

# SVE vector register width. The current backend/sve/ implementation only supports 128 bits.
# Set to 256 or 512 once those backends are extended to support scalable widths.
set(VECTORIZATION_SVE_VECTOR_BITS "128" CACHE STRING
                                              "SVE vector register width in bits: 128, 256, 512"
)
set_property(CACHE VECTORIZATION_SVE_VECTOR_BITS PROPERTY STRINGS 128 256 512)
if(NOT VECTORIZATION_SVE_VECTOR_BITS MATCHES "^(128|256|512)$")
  message(FATAL_ERROR "VECTORIZATION_SVE_VECTOR_BITS must be 128, 256, or 512")
endif()

# Manual-unroll factor for the vectorized hot loops in expressions_evaluator.h (run/accumulate/
# hmin/hmax): how many independent simd<T> registers are processed per software loop iteration.
# 1 (default) reproduces today's single-register-per-step codegen exactly. Values >1 give the
# compiler N independent accumulator/temp chains per iteration instead of one, which hides the
# latency of FMA/div/transcendental ops (and, for reductions, breaks the serial dependency chain
# through the accumulator) at the cost of more registers and code size.
set(VECTORIZATION_PACKET_SIZE
    "1"
    CACHE
      STRING
      "SIMD registers processed per unrolled loop iteration in the expression evaluator (1,2,3,...)"
)
if(NOT VECTORIZATION_PACKET_SIZE MATCHES "^[1-9][0-9]*$")
  message(
    FATAL_ERROR
      "VECTORIZATION_PACKET_SIZE must be a positive decimal integer (got '${VECTORIZATION_PACKET_SIZE}')"
  )
endif()
if(VECTORIZATION_PACKET_SIZE GREATER 16)
  message(
    FATAL_ERROR "VECTORIZATION_PACKET_SIZE must be at most 16 (got '${VECTORIZATION_PACKET_SIZE}')"
  )
endif()

# Resolve automatic LTO before forwarding it to dependencies. CUDA and sccache
# reject LTO; CMake's MSVC auto-export scanner cannot read /GL object files.
if(VECTORIZATION_LTO_MODE STREQUAL "auto"
   AND (VECTORIZATION_GPU_BACKEND STREQUAL "cuda"
        OR (VECTORIZATION_ENABLE_CACHE AND VECTORIZATION_CACHE_BACKEND STREQUAL "sccache")
        OR (MSVC AND BUILD_SHARED_LIBS))
)
  message(
    STATUS "Vectorization: automatic LTO disabled for this GPU/cache/shared-library configuration"
  )
  set(VECTORIZATION_LTO_MODE off CACHE STRING "LTO mode for Vectorization" FORCE)
endif()

# Set dependency options only after every public flag has been declared.
# Resolve HIP before Memory and Scalars enable the language themselves, so
# SDK compiler discovery and headless architecture defaults reach them too.
if(VECTORIZATION_GPU_BACKEND STREQUAL "hip")
  include("${CMAKE_CURRENT_SOURCE_DIR}/Cmake/tools/hip.cmake")
endif()
# CUDA is enabled here, not by a dependency, so that every directory shares the
# identified compiler and CMake's CUDA language rules (see Cmake/tools/cuda.cmake).
if(VECTORIZATION_GPU_BACKEND STREQUAL "cuda")
  include("${CMAKE_CURRENT_SOURCE_DIR}/Cmake/tools/cuda.cmake")
endif()
include("${CMAKE_CURRENT_SOURCE_DIR}/Cmake/dependencies.cmake")

# Logging is required — Vectorization log/check/throw macros go through the Logging
# library, which configures its own fmt dependency; added on demand.
xsigma_add_logging()
if(NOT TARGET Logging::Logging)
  message(
    FATAL_ERROR
      "Vectorization requires Logging::Logging. xsigma_add_logging() should have provided it — is ThirdParty/Logging initialized?"
  )
endif()

# Memory is required — allocator, data_ptr, data_view, and device_enum live there.
if(NOT TARGET Memory::Memory)
  message(
    FATAL_ERROR
      "Vectorization requires Memory::Memory. Configure Memory in this tree (full build or --project.vectorization, which now enables Memory)."
  )
endif()

# Scalars is required — SIMD backend implementations (backend/simd.h, scalar_helper_functions.h, etc.) live there.
if(NOT TARGET Scalars::Scalars)
  message(FATAL_ERROR "Vectorization requires Scalars::Scalars. Configure Scalars in this tree.")
endif()

# Profiler presence — detected from the CMake target; not a user option.
# Lets kernel entry points call PROFILER_SCOPE from `<profiler.h>`.
# Profiler is a sibling XSigma repo, resolved via find_package() only
# (ThirdParty/profiler.cmake) — not a vendored third-party library.
xsigma_add_profiler()
if(TARGET Profiler::Profiler)
  set(_vec_has_profiler 1)
else()
  set(_vec_has_profiler 0)
endif()

# LinearAlgebra is required — matrix decompositions, solvers, and BLAS/LAPACK
# backends live there (Cholesky, LU, QR, SVD, eigenvalue, least squares, etc.).
xsigma_add_linearalgebra()
if(NOT TARGET LinearAlgebra::LinearAlgebra)
  message(
    FATAL_ERROR
      "Vectorization requires LinearAlgebra::LinearAlgebra. xsigma_add_linearalgebra() should have provided it — is ThirdParty/LinearAlgebra initialized?"
  )
endif()

# Parallel is optional — SMP thread-pool backend for parallel_for in tensor evaluation.
# Gated by VECTORIZATION_ENABLE_PARALLEL; when OFF the evaluator falls back to a serial path.
if(VECTORIZATION_ENABLE_PARALLEL)
  xsigma_add_parallel()
  if(NOT TARGET Parallel::Parallel)
    message(
      FATAL_ERROR
        "VECTORIZATION_ENABLE_PARALLEL=ON but Parallel::Parallel was not found. "
        "Is ThirdParty/Parallel initialized?\n"
        "  git submodule update --init --recursive ThirdParty/Parallel"
    )
  endif()
endif()

# =============================================================================
# SECTION 3 — CMake
# module includes
# =============================================================================
include(checks)
include(build_type)
include(platform)
include(cache)
include(utils)

# Auto-downgrade to "no" if the requested CPU SIMD tier is unsupported
# (e.g. ARM64 has no x86 SSE/AVX).  HIP/CUDA are GPU backends — skip this check for them.
if(NOT VECTORIZATION_CPU_BACKEND STREQUAL "no" AND NOT VECTORIZATION)
  message(
    WARNING
      "VECTORIZATION_CPU_BACKEND '${VECTORIZATION_CPU_BACKEND}' is not supported by this compiler/architecture. "
      "Falling back to VECTORIZATION_CPU_BACKEND=no."
  )
  set(VECTORIZATION_CPU_BACKEND "no"
      CACHE STRING "CPU SIMD backend. Options: no, sse, avx, avx2, avx512, neon, sve" FORCE
  )
endif()

# Other libraries must not include Vectorization CMake modules; expose probes for Core et al.
if(HAS_EXCEPTION_PTR)
  set(PROJECT_HAS_EXCEPTION_PTR 1 CACHE INTERNAL "XSigma: std::exception_ptr (Vectorization utils)"
                                        FORCE
  )
else()
  set(PROJECT_HAS_EXCEPTION_PTR 0 CACHE INTERNAL "XSigma: std::exception_ptr (Vectorization utils)"
                                        FORCE
  )
endif()
foreach(_simd IN ITEMS SSE AVX AVX2 AVX512 NEON SVE)
  if(HAS_${_simd})
    set(PROJECT_${_simd} 1 CACHE INTERNAL "XSigma: SIMD (Vectorization utils)" FORCE)
  else()
    set(PROJECT_${_simd} 0 CACHE INTERNAL "XSigma: SIMD (Vectorization utils)" FORCE)
  endif()
endforeach()
set(VECTORIZATION_COMPILER_FLAGS "${VECTORIZATION_COMPILER_FLAGS}"
    CACHE INTERNAL "XSigma: SIMD flags from Vectorization utils" FORCE
)
message("-- SIMD compiler flags: ${VECTORIZATION_COMPILER_FLAGS}")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${VECTORIZATION_COMPILER_FLAGS}")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${VECTORIZATION_COMPILER_FLAGS}")

# =============================================================================
# SECTION 2 —
# VECTORIZATION_CPU_BACKEND / VECTORIZATION_GPU_BACKEND → VECTORIZATION_HAS_* defines and backend trees
# =============================================================================
if(VECTORIZATION_ENABLE_SANITIZER)
  include(sanitize)
endif()
if(VECTORIZATION_ENABLE_SPELL)
  include(spell)
endif()
if(VECTORIZATION_ENABLE_VALGRIND)
  include(valgrind)
endif()
include(helper_macros)
if(VECTORIZATION_ENABLE_COVERAGE)
  include(coverage)
elseif(MSVC)
  string(APPEND CMAKE_EXE_LINKER_FLAGS " /DEBUG:FULL")
  string(APPEND CMAKE_SHARED_LINKER_FLAGS " /DEBUG:FULL")
endif()

# --- CPU backend → VECTORIZATION_HAS_* (one-hot, driven by VECTORIZATION_CPU_BACKEND) ---
set(VECTORIZATION_COMPILE_DEFINITIONS "")
if(VECTORIZATION_CPU_BACKEND STREQUAL "sse")
  list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_HAS_SSE=1)
else()
  list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_HAS_SSE=0)
endif()

# AVX2 implies AVX; set once to avoid duplicate -DVECTORIZATION_HAS_AVX on the command line.
if(VECTORIZATION_CPU_BACKEND STREQUAL "avx" OR VECTORIZATION_CPU_BACKEND STREQUAL "avx2")
  list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_HAS_AVX=1)
else()
  list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_HAS_AVX=0)
endif()
if(VECTORIZATION_CPU_BACKEND STREQUAL "avx2")
  list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_HAS_AVX2=1)
else()
  list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_HAS_AVX2=0)
endif()
if(VECTORIZATION_CPU_BACKEND STREQUAL "avx512")
  list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_HAS_AVX512=1)
else()
  list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_HAS_AVX512=0)
endif()
if(VECTORIZATION_CPU_BACKEND STREQUAL "neon")
  list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_HAS_NEON=1)
else()
  list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_HAS_NEON=0)
endif()
if(VECTORIZATION_CPU_BACKEND STREQUAL "sve")
  list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_HAS_SVE=1)
else()
  list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_HAS_SVE=0)
endif()

# --- GPU backend → VECTORIZATION_HAS_* (driven by VECTORIZATION_GPU_BACKEND) ---
if(VECTORIZATION_GPU_BACKEND STREQUAL "cuda")
  list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_HAS_CUDA=1 VECTORIZATION_HAS_HIP=0
       VECTORIZATION_HAS_METAL=0
  )
elseif(VECTORIZATION_GPU_BACKEND STREQUAL "hip")
  list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_HAS_CUDA=0 VECTORIZATION_HAS_HIP=1
       VECTORIZATION_HAS_METAL=0
  )
elseif(VECTORIZATION_GPU_BACKEND STREQUAL "metal")
  list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_HAS_CUDA=0 VECTORIZATION_HAS_HIP=0
       VECTORIZATION_HAS_METAL=1
  )
else()
  list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_HAS_CUDA=0 VECTORIZATION_HAS_HIP=0
       VECTORIZATION_HAS_METAL=0
  )
endif()

# vectorization_tag_gpu_expression_sources(<files...> [RESULT_LANGUAGE <var>])
#
# A .cpp that composes and evaluates a vectorization expression against a CUDA/HIP tensor
# (`c = a + b`) instantiates the templated __global__ kernel in expressions_evaluator_gpu.h
# for that exact expression type, so it must be compiled in device-language mode
# (CMake source LANGUAGE CUDA/HIP) for __CUDACC__/__HIPCC__ to be defined and that dispatch
# branch to actually compile in — otherwise it silently falls through to the CPU path (see
# expressions_evaluator.h's check_cpu_reachable()). GPU backend selection is a single,
# whole-build, mutually exclusive choice (VECTORIZATION_GPU_BACKEND), so a file tagged this
# way still compiles its CPU fallback path unconditionally in the same object; this is purely
# additive over plain CXX, never a second/duplicate compile of the file.
#
# Centralizes the if(cuda)/elseif(hip) pairing so call sites (Testing/Cxx/CMakeLists.txt:
# TestTensorGpu.cpp, BenchmarkTensorGpu.cpp) don't each re-derive it. A no-op for backend
# "none"/"metal": Metal is ordinary Objective-C++ gated by VECTORIZATION_HAS_METAL, not
# __CUDACC__/__HIPCC__, so it needs no device-language tagging. Pass RESULT_LANGUAGE <var> to
# receive "CUDA"/"HIP"/"" when a caller needs to branch further on which one was applied.
function(vectorization_tag_gpu_expression_sources)
  cmake_parse_arguments(_vtg "" "RESULT_LANGUAGE" "" ${ARGN})
  set(_vtg_lang "")
  if(VECTORIZATION_GPU_BACKEND STREQUAL "cuda")
    set_source_files_properties(${_vtg_UNPARSED_ARGUMENTS} PROPERTIES LANGUAGE CUDA)
    set(_vtg_lang "CUDA")
  elseif(VECTORIZATION_GPU_BACKEND STREQUAL "hip")
    set_source_files_properties(${_vtg_UNPARSED_ARGUMENTS} PROPERTIES LANGUAGE HIP)
    set(_vtg_lang "HIP")
  endif()
  if(_vtg_RESULT_LANGUAGE)
    set(${_vtg_RESULT_LANGUAGE} "${_vtg_lang}" PARENT_SCOPE)
  endif()
endfunction()

list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_HAS_PROFILER=${_vec_has_profiler})
# VECTORIZATION_VECTORIZED: 1 when any CPU SIMD backend is active (GPU does not affect this).
if(VECTORIZATION_CPU_BACKEND MATCHES "^(sse|avx|avx2|avx512|neon|sve)$")
  list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_VECTORIZED=1)
else()
  list(APPEND VECTORIZATION_COMPILE_DEFINITIONS VECTORIZATION_VECTORIZED=0)
endif()
list(APPEND VECTORIZATION_COMPILE_DEFINITIONS
     VECTORIZATION_PACKET_SIZE=${VECTORIZATION_PACKET_SIZE}
)

set(VECTORIZATION_DEPENDENCY_COMPILE_DEFINITIONS "")
list(APPEND VECTORIZATION_DEPENDENCY_COMPILE_DEFINITIONS ${VECTORIZATION_COMPILE_DEFINITIONS})
set(VECTORIZATION_DEPENDENCY_LINK_DIRS "")

# =============================================================================
# SECTION 4 — Source
# discovery with SIMD-tier filtering
# =============================================================================
set(CMAKE_CXX_STANDARD ${VECTORIZATION_CXX_STANDARD})

file(GLOB_RECURSE headers LIST_DIRECTORIES false "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h"
                                                 "${CMAKE_CURRENT_SOURCE_DIR}/include/*.inl"
)
file(GLOB_RECURSE sources LIST_DIRECTORIES false "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cxx"
                                                 "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
)
file(GLOB_RECURSE templates LIST_DIRECTORIES false "${CMAKE_CURRENT_SOURCE_DIR}/include/*.hxx")

list(FILTER sources EXCLUDE REGEX ".*/Testing/.*")
list(FILTER headers EXCLUDE REGEX ".*/Testing/.*")
list(FILTER templates EXCLUDE REGEX ".*/Testing/.*")

# =============================================================================
# SECTION 5 — Target
# definition
# =============================================================================
add_library(Vectorization ${sources} ${headers} ${templates})
xsigma_target_apply_lto(Vectorization VECTORIZATION)
if(VECTORIZATION_ENABLE_SANITIZER)
  xsigma_configure_sanitizer(VECTORIZATION)
endif()
xsigma_find_linker(${VECTORIZATION_LINKER_CHOICE} Vectorization VECTORIZATION_LTO_MODE)
xsigma_target_apply_cache(Vectorization VECTORIZATION_ENABLE_CACHE VECTORIZATION_CACHE_BACKEND)
xsigma_target_optional_icecc(Vectorization VECTORIZATION_ENABLE_ICECC)

# --- DLL-export macros (VECTORIZATION_API in source-tree vectorization_export.h) ---
if(BUILD_SHARED_LIBS)
  target_compile_definitions(
    Vectorization PUBLIC VECTORIZATION_SHARED_DEFINE PRIVATE VECTORIZATION_BUILDING_DLL
  )
  if(COMMAND xsigma_set_target_output_directories)
    xsigma_set_target_output_directories(Vectorization)
  endif()
else()
  target_compile_definitions(Vectorization PUBLIC VECTORIZATION_STATIC_DEFINE)
endif()

add_library(Vectorization::Vectorization ALIAS Vectorization)

configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/Testing/VectorizationTest.h.in"
  "${CMAKE_CURRENT_BINARY_DIR}/Testing/VectorizationTest.h" @ONLY
)

set_target_properties(
  Vectorization PROPERTIES CXX_STANDARD ${VECTORIZATION_CXX_STANDARD} CXX_STANDARD_REQUIRED ON
                           CXX_EXTENSIONS OFF
)

# ---- HIP GPU backend -------------------------------------------------------
if(VECTORIZATION_GPU_BACKEND STREQUAL "hip")
  include(hip)
  vectorization_apply_hip_flags(Vectorization)
endif()

# ---- CUDA GPU backend -------------------------------------------------------
if(VECTORIZATION_GPU_BACKEND STREQUAL "cuda")
  vectorization_apply_cuda_flags(Vectorization)
endif()

# ---- Metal GPU backend ------------------------------------------------------
# Unlike CUDA/HIP, Metal has no CMake "language"/unified host+device compiler pass. The
# MSL kernel source and the .mm dispatch/allocator glue now live in ThirdParty/Scalars
# (see Scalars's cmake/gpu_backend.cmake), which builds and links them into
# Scalars::Scalars when SCALARS_GPU_BACKEND=metal; Vectorization only needs the
# Objective-C++ language and the Metal/Foundation frameworks enabled for its own
# Objective-C++ sources (e.g. Testing/Cxx's Metal tests). See
# expressions/expressions_evaluator_metal.h for the rest of the design.
if(VECTORIZATION_GPU_BACKEND STREQUAL "metal")
  enable_language(OBJCXX)
  set(CMAKE_OBJCXX_STANDARD ${VECTORIZATION_CXX_STANDARD})
  set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

  find_library(METAL_FRAMEWORK Metal REQUIRED)
  find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)

  target_link_libraries(Vectorization PUBLIC ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
  message(STATUS "Vectorization: Metal GPU backend enabled (framework: ${METAL_FRAMEWORK})")
endif()
if(MSVC)
  target_compile_options(Vectorization PRIVATE /WX)
  if(EXISTS "${PROJECT_SOURCE_DIR}/PRETORIAN.natvis")
    target_sources(Vectorization PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/PRETORIAN.natvis>)
  endif()
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND VECTORIZATION_CPU_BACKEND STREQUAL "sse")
    target_compile_definitions(Vectorization PUBLIC VECTORIZATION_CLANG_CL)
  endif()
else()
  target_compile_options(Vectorization PRIVATE -include cstdlib)
endif()

# Apply SIMD flags as PUBLIC target options so all consumers inherit the correct ISA.
if(VECTORIZATION_COMPILER_FLAGS)
  if(MSVC)
    separate_arguments(_vec_simd_flags_list WINDOWS_COMMAND "${VECTORIZATION_COMPILER_FLAGS}")
  else()
    separate_arguments(_vec_simd_flags_list UNIX_COMMAND "${VECTORIZATION_COMPILER_FLAGS}")
  endif()
  # nvcc takes a bare /arch or /D option as a second input file ("A single input
  # file is required"), so forward host flags with -Xcompiler as Scalars does.
  # Clang as the CUDA compiler takes them directly.
  foreach(_vec_simd_flag IN LISTS _vec_simd_flags_list)
    target_compile_options(
      Vectorization PUBLIC "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=${_vec_simd_flag}>"
                           "$<$<NOT:$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>>:${_vec_simd_flag}>"
    )
  endforeach()
  unset(_vec_simd_flag)
endif()

# =============================================================================
# SECTION 6 — Include
# directories and link libraries
# =============================================================================
target_include_directories(
  Vectorization
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
         $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/Testing>
         $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/Testing>
         $<INSTALL_INTERFACE:include/Vectorization>
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
if(VECTORIZATION_DEPENDENCY_INCLUDE_DIRS)
  target_include_directories(Vectorization PUBLIC ${VECTORIZATION_DEPENDENCY_INCLUDE_DIRS})
  message(STATUS "Vectorization: extra include dirs: ${VECTORIZATION_DEPENDENCY_INCLUDE_DIRS}")
endif()

# Sibling packages own their exports and transitive runtime dependencies.
# The installed Vectorization config restores them through find_dependency().
target_link_libraries(Vectorization PUBLIC $<BUILD_INTERFACE:Logging::Logging>)
target_link_libraries(Vectorization PUBLIC $<BUILD_INTERFACE:Memory::Memory>)
target_link_libraries(Vectorization PUBLIC $<BUILD_INTERFACE:Scalars::Scalars>)
if(_vec_has_profiler)
  target_link_libraries(Vectorization PUBLIC $<BUILD_INTERFACE:Profiler::Profiler>)
endif()
target_link_libraries(Vectorization PUBLIC $<BUILD_INTERFACE:LinearAlgebra::LinearAlgebra>)
if(VECTORIZATION_ENABLE_PARALLEL)
  target_compile_definitions(Vectorization PUBLIC VECTORIZATION_ENABLE_PARALLEL=1)
  target_link_libraries(Vectorization PUBLIC $<BUILD_INTERFACE:Parallel::Parallel>)
else()
  target_compile_definitions(Vectorization PUBLIC VECTORIZATION_ENABLE_PARALLEL=0)
endif()
if(VECTORIZATION_DEPENDENCY_LIBS)
  target_link_libraries(Vectorization PUBLIC ${VECTORIZATION_DEPENDENCY_LIBS})
  message(STATUS "Vectorization: linked dependencies: ${VECTORIZATION_DEPENDENCY_LIBS}")
endif()
if(VECTORIZATION_DEPENDENCY_LINK_DIRS)
  target_link_directories(Vectorization PUBLIC ${VECTORIZATION_DEPENDENCY_LINK_DIRS})
  message(STATUS "Vectorization: dependency link dirs: ${VECTORIZATION_DEPENDENCY_LINK_DIRS}")
endif()

if(VECTORIZATION_DEPENDENCY_COMPILE_DEFINITIONS)
  target_compile_definitions(Vectorization PUBLIC ${VECTORIZATION_DEPENDENCY_COMPILE_DEFINITIONS})
  message(
    STATUS "Vectorization: compile definitions: ${VECTORIZATION_DEPENDENCY_COMPILE_DEFINITIONS}"
  )
endif()
if(VECTORIZATION_ENABLE_CLANGTIDY)
  include(clang_tidy)
  xsigma_target_clang_tidy(Vectorization ${VECTORIZATION_ENABLE_FIX})
endif()
if(VECTORIZATION_ENABLE_IWYU)
  include(iwyu)
  xsigma_apply_iwyu(Vectorization)
endif()
source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}" FILES ${sources} ${headers} ${templates})

# =============================================================================
# SECTION 7 —
# Installation
# =============================================================================
install(
  TARGETS Vectorization
  EXPORT VectorizationTargets
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin
  INCLUDES
  DESTINATION include
)
install(
  DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/"
  DESTINATION include/Vectorization
  FILES_MATCHING
  PATTERN "*.h"
  PATTERN "*.hxx"
  PATTERN "*.inl"
  PATTERN "Testing" EXCLUDE
  PATTERN "Cmake" EXCLUDE
)

# --- CMake package config (find_package(Vectorization) support) ---
# Mirrors the Logging/Parallel pattern: install(EXPORT) below generates
# VectorizationTargets.cmake with the real imported-target machinery, and
# VectorizationConfig.cmake.in adds the find_dependency() calls for
# Logging/Memory (always linked) and CUDA/HIP (only when the matching
# VECTORIZATION_GPU_BACKEND is active) that a downstream find_package()
# needs before VectorizationTargets.cmake references those targets.
include(CMakePackageConfigHelpers)

configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/Cmake/VectorizationConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/VectorizationConfig.cmake"
  INSTALL_DESTINATION lib/cmake/Vectorization
)

write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/VectorizationConfigVersion.cmake"
  # Hardcoded rather than ${PROJECT_VERSION}: when Vectorization is embedded
  # via add_subdirectory (CMAKE_SOURCE_DIR != CMAKE_CURRENT_SOURCE_DIR in the
  # root CMakeLists.txt), the project(Vectorization VERSION 1.0.0 ...) call
  # that would set PROJECT_VERSION never runs, so PROJECT_VERSION belongs to
  # whichever project is outermost. Keep this in sync with the VERSION in the
  # root CMakeLists.txt's project() call.
  VERSION 1.0.0
  COMPATIBILITY SameMajorVersion
)

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/VectorizationConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/VectorizationConfigVersion.cmake"
        DESTINATION lib/cmake/Vectorization
)

install(
  EXPORT VectorizationTargets
  NAMESPACE Vectorization::
  FILE VectorizationTargets.cmake
  DESTINATION lib/cmake/Vectorization
)

# =============================================================================
# SECTION 8 — Testing
# =============================================================================
if(VECTORIZATION_ENABLE_TESTING)
  add_subdirectory(Testing/Cxx)
endif()
if(VECTORIZATION_ENABLE_VALGRIND AND VECTORIZATION_ENABLE_TESTING)
  xsigma_apply_valgrind_timeouts()
endif()

# =============================================================================
# SECTION 9 — Summary
# message
# =============================================================================
message("")
message("******** Vectorization module (CMake flags) ********")
message("  CPU backend          : ${VECTORIZATION_CPU_BACKEND}")
message("  GPU backend          : ${VECTORIZATION_GPU_BACKEND}")
if(VECTORIZATION_GPU_BACKEND STREQUAL "cuda")
  message("  CUDA architectures   : ${VECTORIZATION_CUDA_ARCHITECTURES}")
  message("  CUDA compiler        : ${CMAKE_CUDA_COMPILER_ID}")
endif()
if(VECTORIZATION_GPU_BACKEND STREQUAL "hip")
  message("  GPU architectures    : ${VECTORIZATION_GPU_ARCHITECTURES}")
  message("  HIP compiler         : ${CMAKE_HIP_COMPILER}")
endif()
message("  Packet size          : ${VECTORIZATION_PACKET_SIZE}")
if(DEFINED VECTORIZATION_SVML_STATUS)
  message("  SVML                 : ${VECTORIZATION_SVML_STATUS}")
else()
  message("  SVML                 : ${VECTORIZATION_ENABLE_SVML}")
endif()
message("  SLEEF                : ${VECTORIZATION_ENABLE_SLEEF}")
message("  Accelerate           : ${VECTORIZATION_ENABLE_ACCELERATE}")
message("  MKL comparisons      : ${VECTORIZATION_ENABLE_MKL}")
message("  BLAS                 : ${VECTORIZATION_ENABLE_BLAS}")
message("  BLIS                 : ${VECTORIZATION_ENABLE_BLIS}")
message("  LU pivoting          : ${VECTORIZATION_ENABLE_LU_PIVOTING}")
message("  Mimalloc             : ${VECTORIZATION_ENABLE_MIMALLOC}")
message("  Magic enum           : ${VECTORIZATION_ENABLE_MAGICENUM}")
message("  LibTorch             : ${VECTORIZATION_ENABLE_LIBTORCH}")
message("  Memory               : required (Memory::Memory)")
message("  Logging              : required (Logging::Logging)")
message("  Scalars              : required (Scalars::Scalars)")
message("  LinearAlgebra        : required (LinearAlgebra::LinearAlgebra)")
message("  Parallel             : ${VECTORIZATION_ENABLE_PARALLEL}")
message("  Profiler             : ${_vec_has_profiler}")
message("  Cxx standard         : ${VECTORIZATION_CXX_STANDARD}")
message("  Cache                : ${VECTORIZATION_ENABLE_CACHE}")
message("  Cache backend        : ${VECTORIZATION_CACHE_BACKEND}")
message("  Icecc                : ${VECTORIZATION_ENABLE_ICECC}")
xsigma_print_lto_linker_summary(VECTORIZATION)
message("  Coverage             : ${VECTORIZATION_ENABLE_COVERAGE}")
message("  Testing              : ${VECTORIZATION_ENABLE_TESTING}")
message("  Benchmark            : ${VECTORIZATION_ENABLE_BENCHMARK}")
message("  Clang-tidy           : ${VECTORIZATION_ENABLE_CLANGTIDY}")
message("  Fix                  : ${VECTORIZATION_ENABLE_FIX}")
message("  Iwyu                 : ${VECTORIZATION_ENABLE_IWYU}")
message("  Sanitizer            : ${VECTORIZATION_ENABLE_SANITIZER}")
message("  Sanitizer type       : ${VECTORIZATION_SANITIZER_TYPE}")
message("  Spell                : ${VECTORIZATION_ENABLE_SPELL}")
message("  Valgrind             : ${VECTORIZATION_ENABLE_VALGRIND}")
message("")
message("Build:")
message("  C++ standard         : ${CMAKE_CXX_STANDARD}")
message("  C flags              : ${CMAKE_C_FLAGS}")
message("  CXX flags            : ${CMAKE_CXX_FLAGS}")
message("  Shared linker flags  : ${CMAKE_SHARED_LINKER_FLAGS}")
message("")
