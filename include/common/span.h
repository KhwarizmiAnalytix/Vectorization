// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#pragma once

#include "common/vectorization_macros.h"

// C++20 and later: vectorization::span is std::span.
// C++17: a minimal stand-in with the same construction / size / indexing /
// iterator surface used by tensor shape accessors.
#if __cplusplus >= 202002L
#include <span>

namespace vectorization
{
using std::span;
}

#else

#include <cstddef>
#include <type_traits>

namespace vectorization
{
template <typename T> class span
{
public:
    using element_type = T;
    using value_type   = std::remove_cv_t<T>;
    using size_type    = std::size_t;
    using pointer      = T*;
    using reference    = T&;
    using iterator     = pointer;

    constexpr span() noexcept : data_(nullptr), size_(0) {}

    constexpr span(pointer ptr, size_type count) noexcept : data_(ptr), size_(count) {}

    constexpr iterator                     begin() const noexcept { return data_; }
    constexpr iterator                     end() const noexcept { return data_ + size_; }
    constexpr size_type                    size() const noexcept { return size_; }
    constexpr pointer                      data() const noexcept { return data_; }
    VECTORIZATION_NODISCARD constexpr bool empty() const noexcept { return size_ == 0; }

    constexpr reference operator[](size_type idx) const noexcept { return data_[idx]; }

private:
    pointer   data_;
    size_type size_;
};
}  // namespace vectorization

#endif
