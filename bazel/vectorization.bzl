# SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

"""Compiler options and feature definitions for Vectorization targets."""

# C++ standard for Vectorization — mirrors CMake VECTORIZATION_CXX_STANDARD (default: 20)
VECTORIZATION_CXX_STD = "c++20"

def vectorization_copts():
    return select({
        "@platforms//os:windows": [
            "/std:" + VECTORIZATION_CXX_STD,
            "/Zc:__cplusplus",  # expose correct __cplusplus value (mirrors CMake /Zc:__cplusplus)
            "/EHsc",  # structured exception handling
            "/bigobj",  # large object files (mirrors CMake /bigobj)
            "/utf-8",  # UTF-8 source/output encoding (mirrors CMake /utf-8)
            "/wd4244",  # narrowing conversion (mirrors CMake /wd4244)
            "/wd4267",  # size_t → int conversion (mirrors CMake /wd4267)
            "/wd4715",  # not all control paths return (mirrors CMake /wd4715)
            "/wd4018",  # signed/unsigned comparison (mirrors CMake /wd4018)
            "/WX",  # warnings as errors (mirrors CMake /WX)
        ],
        "//conditions:default": [
            "-std=" + VECTORIZATION_CXX_STD,
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-include",
            "cstdlib",
        ],
    })

def vectorization_defines():
    """Returns compile definitions for the Vectorization library.

    Mirrors this repo's CMakeLists.txt VECTORIZATION_HAS_* flags.
    Optional math providers belong to Scalars. LibTorch comparisons are
    CMake-only and are compiled out here (=0).

    Returns:
        Configurable feature definitions for the library and its consumers.
    """
    defines = ["VECTORIZATION_PACKET_SIZE=1"] + select({
        "@platforms//os:windows": [
            "_CRT_SECURE_NO_DEPRECATE",
            "_CRT_NONSTDC_NO_DEPRECATE",
            "_CRT_SECURE_NO_WARNINGS",
            "_SCL_SECURE_NO_DEPRECATE",
            "_SCL_SECURE_NO_WARNINGS",
        ],
        "//conditions:default": [],
    })

    # --- CPU backend -> VECTORIZATION_HAS_* (one-hot, driven by cpu_* config_settings) ---

    # SSE
    defines += select({
        "//bazel:cpu_sse": ["VECTORIZATION_HAS_SSE=1"],
        "//conditions:default": ["VECTORIZATION_HAS_SSE=0"],
    })

    # AVX2 implies AVX; set once to avoid a duplicate -DVECTORIZATION_HAS_AVX define.
    defines += select({
        "//bazel:cpu_avx": ["VECTORIZATION_HAS_AVX=1"],
        "//bazel:cpu_avx2": ["VECTORIZATION_HAS_AVX=1"],
        "//conditions:default": ["VECTORIZATION_HAS_AVX=0"],
    })

    defines += select({
        "//bazel:cpu_avx2": ["VECTORIZATION_HAS_AVX2=1"],
        "//conditions:default": ["VECTORIZATION_HAS_AVX2=0"],
    })

    defines += select({
        "//bazel:cpu_avx512": ["VECTORIZATION_HAS_AVX512=1"],
        "//conditions:default": ["VECTORIZATION_HAS_AVX512=0"],
    })

    defines += select({
        "//bazel:cpu_neon": ["VECTORIZATION_HAS_NEON=1"],
        "//conditions:default": ["VECTORIZATION_HAS_NEON=0"],
    })

    defines += select({
        "//bazel:cpu_sve": ["VECTORIZATION_HAS_SVE=1"],
        "//conditions:default": ["VECTORIZATION_HAS_SVE=0"],
    })

    # VECTORIZATION_VECTORIZED: 1 when any CPU SIMD backend is active.
    defines += select({
        "//bazel:cpu_sse": ["VECTORIZATION_VECTORIZED=1"],
        "//bazel:cpu_avx": ["VECTORIZATION_VECTORIZED=1"],
        "//bazel:cpu_avx2": ["VECTORIZATION_VECTORIZED=1"],
        "//bazel:cpu_avx512": ["VECTORIZATION_VECTORIZED=1"],
        "//bazel:cpu_neon": ["VECTORIZATION_VECTORIZED=1"],
        "//bazel:cpu_sve": ["VECTORIZATION_VECTORIZED=1"],
        "//conditions:default": ["VECTORIZATION_VECTORIZED=0"],
    })

    # --- GPU backend -> VECTORIZATION_HAS_* (driven by enable_{cuda,hip,metal}) ---
    defines += select({
        "//bazel:enable_cuda": ["VECTORIZATION_HAS_CUDA=1"],
        "//conditions:default": ["VECTORIZATION_HAS_CUDA=0"],
    })
    defines += select({
        "//bazel:enable_hip": ["VECTORIZATION_HAS_HIP=1"],
        "//conditions:default": ["VECTORIZATION_HAS_HIP=0"],
    })
    defines += select({
        "//bazel:enable_metal": ["VECTORIZATION_HAS_METAL=1"],
        "//conditions:default": ["VECTORIZATION_HAS_METAL=0"],
    })

    # CMake-only backends: never wired to a --define in this repo's Bazel build.
    defines += [
        "VECTORIZATION_HAS_LIBTORCH=0",
        "VECTORIZATION_HAS_MKL=0",
    ]

    # Profiler presence (mirrors _vec_has_profiler in CMakeLists.txt).
    defines += select({
        "//bazel:disable_profiler": ["VECTORIZATION_HAS_PROFILER=0"],
        "//conditions:default": ["VECTORIZATION_HAS_PROFILER=1"],
    })

    # Test builds define VECTORIZATION_HAS_GTEST=1 directly (see Testing/Cxx/BUILD.bazel);
    # the library itself does not depend on GoogleTest.

    return defines

def vectorization_linkopts():
    return select({
        "@platforms//os:windows": [],
        "@platforms//os:macos": [
            "-undefined",
            "dynamic_lookup",
        ],
        "//conditions:default": [
            "-lpthread",
            "-ldl",
        ],
    }) + select({
        # rules_cuda's Windows runtime links cudadevrt.lib, which names the
        # static CRT (LIBCMT) while everything else uses the DLL CRT
        # (LNK4098). Keep the static CRT out, as the DLL CRT build requires.
        Label("//bazel:enable_cuda_windows"): ["/NODEFAULTLIB:LIBCMT"],
        "//conditions:default": [],
    })

def vectorization_gpu_copts():
    """Returns extra compile options for GPU backend bridge sources.

    For the CUDA backend the expression-template .cpp sources include
    <cuda_runtime.h>, which on MSVC requires the conforming preprocessor.
    For the HIP backend no extra compiler flags are needed — the ROCm headers
    are found via the toolchain's default include paths.
    Mirrors linear_algebra_gpu_copts() in LinearAlgebra.
    """
    return select({
        Label("//bazel:enable_cuda_windows"): ["/Zc:preprocessor"],
        "//conditions:default": [],
    })

def vectorization_cuda_copts():
    """Returns copts for cuda_library targets that compile Vectorization code.

    Mirrors Cmake/tools/cuda.cmake and Cmake/dependencies.cmake:
      nvcc          --expt-relaxed-constexpr: constexpr functions (std::array
                    accessors, lambdas) are callable from __host__ __device__
                    expression code, as Clang CUDA allows by default.
      nvcc/Windows  -diag-suppress=940,1394: nvcc's equivalents of C4715 and
                    C4251, which the cl.exe builds already disable.
                    -diag-suppress=108,174: Windows SDK headers (winnt.h,
                    rpcndr.h, reached through CUDA's NVTX headers). nvcc
                    treats them as system headers only when WindowsSdkDir is
                    set, and rules_cuda passes nvcc just PATH/INCLUDE/TEMP/TMP.
                    The CMake nvcc build still reports both for our code.
      Clang         -Wno-unknown-cuda-version: the toolkit may be newer than
                    the CUDA releases Clang knows.
      Clang/Windows device-only -Wno-ignored-attributes: the device pass
                    ignores every dllexport/dllimport.
    """
    return ["-std=" + VECTORIZATION_CXX_STD] + select({
        "@rules_cuda//cuda:compiler_is_nvcc": ["--expt-relaxed-constexpr"],
        "@rules_cuda//cuda:compiler_is_clang": ["-Wno-unknown-cuda-version"],
        "//conditions:default": [],
    }) + select({
        Label("//bazel:cuda_nvcc_windows"): ["-diag-suppress=108,174,940,1394"],
        Label("//bazel:cuda_clang_windows"): [
            "-Xarch_device",
            "-Wno-ignored-attributes",
        ],
        "//conditions:default": [],
    })

def vectorization_arch_copts():
    """Return ISA compiler flags for the selected CPU backend.

    Mirrors Cmake/tools/utils.cmake's CMAKE_REQUIRED_FLAGS probes
    (VECTORIZATION_COMPILER_FLAGS), which CMakeLists.txt applies as
    PUBLIC target_compile_options so every consumer inherits the correct ISA.
    Bazel copts are not transitive the same way — targets that include
    Vectorization headers using simd<T> directly (rather than only calling
    into pre-built .cpp/.o) must apply the same select() themselves, the way
    Testing/Cxx/BUILD.bazel does.

    Returns:
        Configurable ISA compiler options.
    """

    # A single flat select(): Bazel resolves "cpu_sse_windows" over "cpu_sse" on
    # Windows because the former is a strict specialization of the latter
    # (same define_values, plus a constraint_values match) -- see
    # bazel/BUILD.bazel. Neon/SVE have no Windows target here, so they need no
    # such override.
    return select({
        Label("//bazel:cpu_sse"): ["-msse", "-msse2"],
        Label("//bazel:cpu_avx"): ["-mavx", "-mf16c", "-mfma"],
        Label("//bazel:cpu_avx2"): ["-mavx2", "-mf16c", "-mfma"],
        Label("//bazel:cpu_avx512"): [
            "-mavx512f",
            "-mavx512dq",
            "-mavx512vl",
            "-mavx512bw",
            "-mavx512cd",
            "-mf16c",
            "-mfma",
        ],
        Label("//bazel:cpu_neon"): ["-march=armv8-a"],
        Label("//bazel:cpu_sve"): ["-march=armv8-a+sve", "-msve-vector-bits=128"],
        Label("//bazel:cpu_sse_windows"): ["/arch:SSE2"],
        Label("//bazel:cpu_avx_windows"): ["/arch:AVX", "/D__F16C__"],
        Label("//bazel:cpu_avx2_windows"): ["/arch:AVX2", "/D__F16C__"],
        Label("//bazel:cpu_avx512_windows"): ["/arch:AVX512", "/D__F16C__"],
        "//conditions:default": [],
    })
