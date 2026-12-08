# SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

"""Supported, documented setup options. Arbitrary build-tool flags are rejected."""

OPTIONS = [
    {"name": "shared", "cache": "BUILD_SHARED_LIBS", "kind": "bool"},
    {
        "name": "cuda-architectures",
        "cache": "CMAKE_CUDA_ARCHITECTURES",
        "kind": "string",
    },
    {
        "name": "compile-commands",
        "cache": "CMAKE_EXPORT_COMPILE_COMMANDS",
        "kind": "bool",
    },
    {"name": "hip-architectures", "cache": "CMAKE_HIP_ARCHITECTURES", "kind": "string"},
    {
        "name": "install-includedir",
        "cache": "CMAKE_INSTALL_INCLUDEDIR",
        "kind": "string",
    },
    {"name": "install-libdir", "cache": "CMAKE_INSTALL_LIBDIR", "kind": "string"},
    {"name": "prefix-path", "cache": "CMAKE_PREFIX_PATH", "kind": "string"},
    {"name": "hip-arch-options", "cache": "PROJECT_HIP_ARCH_OPTIONS", "kind": "string"},
    {"name": "native-arch", "cache": "USE_NATIVE_ARCH", "kind": "bool"},
    {
        "name": "cache-backend",
        "cache": "VECTORIZATION_CACHE_BACKEND",
        "kind": "enum",
        "choices": ["none", "ccache", "sccache", "buildcache"],
    },
    {
        "name": "cpu-backend",
        "cache": "VECTORIZATION_CPU_BACKEND",
        "kind": "enum",
        "choices": ["no", "sse", "avx", "avx2", "avx512", "neon", "sve"],
    },
    {"name": "cxx-standard", "cache": "VECTORIZATION_CXX_STANDARD", "kind": "string"},
    {"name": "accelerate", "cache": "VECTORIZATION_ENABLE_ACCELERATE", "kind": "bool"},
    {"name": "benchmark", "cache": "VECTORIZATION_ENABLE_BENCHMARK", "kind": "bool"},
    {"name": "cache", "cache": "VECTORIZATION_ENABLE_CACHE", "kind": "bool"},
    {"name": "clangtidy", "cache": "VECTORIZATION_ENABLE_CLANGTIDY", "kind": "bool"},
    {"name": "coverage", "cache": "VECTORIZATION_ENABLE_COVERAGE", "kind": "bool"},
    {"name": "fix", "cache": "VECTORIZATION_ENABLE_FIX", "kind": "bool"},
    {"name": "icecc", "cache": "VECTORIZATION_ENABLE_ICECC", "kind": "bool"},
    {"name": "iwyu", "cache": "VECTORIZATION_ENABLE_IWYU", "kind": "bool"},
    {"name": "libtorch", "cache": "VECTORIZATION_ENABLE_LIBTORCH", "kind": "bool"},
    {"name": "mkl", "cache": "VECTORIZATION_ENABLE_MKL", "kind": "bool"},
    {
        "name": "enable-parallel",
        "cache": "VECTORIZATION_ENABLE_PARALLEL",
        "kind": "bool",
    },
    {"name": "sanitizer", "cache": "VECTORIZATION_ENABLE_SANITIZER", "kind": "bool"},
    {"name": "sleef", "cache": "VECTORIZATION_ENABLE_SLEEF", "kind": "bool"},
    {"name": "spell", "cache": "VECTORIZATION_ENABLE_SPELL", "kind": "bool"},
    {"name": "svml", "cache": "VECTORIZATION_ENABLE_SVML", "kind": "bool"},
    {"name": "testing", "cache": "VECTORIZATION_ENABLE_TESTING", "kind": "bool"},
    {"name": "valgrind", "cache": "VECTORIZATION_ENABLE_VALGRIND", "kind": "bool"},
    {
        "name": "gpu-backend",
        "cache": "VECTORIZATION_GPU_BACKEND",
        "kind": "enum",
        "choices": ["none", "cuda", "hip", "metal"],
    },
    {"name": "linker-choice", "cache": "VECTORIZATION_LINKER_CHOICE", "kind": "string"},
    {
        "name": "lto-mode",
        "cache": "VECTORIZATION_LTO_MODE",
        "kind": "enum",
        "choices": ["off", "thin", "full", "ipo", "auto"],
    },
    {"name": "packet-size", "cache": "VECTORIZATION_PACKET_SIZE", "kind": "string"},
    {
        "name": "sanitizer-types",
        "cache": "VECTORIZATION_SANITIZER_TYPE",
        "kind": "string",
    },
    {
        "name": "sve-vector-bits",
        "cache": "VECTORIZATION_SVE_VECTOR_BITS",
        "kind": "string",
    },
]
