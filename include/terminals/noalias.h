// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#pragma once

#include <type_traits>

namespace vectorization
{
// The assertion covers source/destination aliasing only. The destination retains
// its shape and must still be injective in every build configuration.
template <typename Destination> class noalias_proxy
{
public:
    explicit noalias_proxy(Destination& dst) : dst_(dst) {}
    noalias_proxy(noalias_proxy const&)            = delete;
    noalias_proxy& operator=(noalias_proxy const&) = delete;

    template <typename E> Destination& operator=(E const& expr)
    {
        if constexpr (std::is_fundamental_v<E>)
        {
            return dst_ = expr;
        }
        else
        {
            return dst_.assign(expr, true);
        }
    }
    template <typename E> Destination& operator+=(E const& expr)
    {
        return dst_.assign(dst_ + expr, true);
    }
    template <typename E> Destination& operator-=(E const& expr)
    {
        return dst_.assign(dst_ - expr, true);
    }

private:
    Destination& dst_;
};
}  // namespace vectorization
