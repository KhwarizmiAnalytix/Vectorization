// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

// Tiny Objective-C++ shim so TestTensorGpu.cpp — which must stay a plain .cpp, shared
// textually with the CUDA/HIP path — can query Metal device presence via a C-linkage
// call instead of becoming Objective-C++ itself.

// Metal SDK acceleration structure headers use INFINITY.
#include <cmath>

#import <Metal/Metal.h>

extern "C" int xsigma_metal_device_count()
{
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    return dev != nil ? 1 : 0;
}
