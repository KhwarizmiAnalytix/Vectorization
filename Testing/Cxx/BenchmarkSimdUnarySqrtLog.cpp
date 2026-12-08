// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

/*
 * Unary SIMD benchmarks: roots, exponentials, logarithms, norm CDF / inverse, rounding, fabs.
 *
 * Target: benchmark_simdunarysqrtlog
 */

#include "BenchmarkSimdUnaryShared.h"

UNARY_BENCH_PAIR(sqrt, 0.25, 4.0)
UNARY_BENCH_PAIR(sqr, -4.0, 4.0)
UNARY_BENCH_PAIR(invsqrt, 0.25, 4.0)
UNARY_BENCH_PAIR(exp, -4.0, 4.0)
UNARY_BENCH_PAIR(exp2, -4.0, 4.0)
UNARY_BENCH_PAIR(expm1, -0.75, 0.75)
UNARY_BENCH_PAIR(log, 0.05, 4.0)
UNARY_BENCH_PAIR(log1p, -0.75, 3.0)
UNARY_BENCH_PAIR(log2, 0.05, 4.0)

#undef UNARY_BENCH_PAIR

BENCHMARK_MAIN();
