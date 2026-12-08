// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

/*
 * Unary SIMD benchmarks: hyperbolic functions.
 *
 * Target: benchmark_simdunaryhyperbolic
 */

#include "BenchmarkSimdUnaryShared.h"

UNARY_BENCH_PAIR(sinh, -3.0, 3.0)
UNARY_BENCH_PAIR(cosh, -3.0, 3.0)
UNARY_BENCH_PAIR(tanh, -3.0, 3.0)
UNARY_BENCH_PAIR(asinh, -3.0, 3.0)
UNARY_BENCH_PAIR(acosh, 1.01, 4.0)
UNARY_BENCH_PAIR(atanh, -0.9, 0.9)

#undef UNARY_BENCH_PAIR

BENCHMARK_MAIN();
