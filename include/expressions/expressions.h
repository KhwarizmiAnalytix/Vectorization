// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

#include <math/scalar_helper_functions.h>

#include "common/vectorization_macros.h"
#include "common/vectorization_type_traits.h"

#define VECTORIZATION_EXPRESSIONS_INCLUDES_INSIDE
#include "expressions/expression_interface.h"
#include "expressions/expressions_functors.h"
#include "expressions/product_expression.h"
#undef VECTORIZATION_EXPRESSIONS_INCLUDES_INSIDE

#define VECTORIZATION_EXPRESSIONS_INCLUDES_INSIDE
#include "expressions/expressions_builder.h"
#include "expressions/expressions_evaluator.h"

#include "expressions/expression_reductions.h"
#undef VECTORIZATION_EXPRESSIONS_INCLUDES_INSIDE
