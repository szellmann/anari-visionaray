// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifdef WITH_OWL

// owl
#ifndef __CUDACC__
#define VSNRAY_OWL_NOT_CUDACC
#endif
#include <owl/owl.h>
// OWL implementations that emulate CUDA may define __CUDACC__; code that
// wasn't compiled as CUDA must not take the CUDA code paths
#ifdef VSNRAY_OWL_NOT_CUDACC
#undef __CUDACC__
#undef VSNRAY_OWL_NOT_CUDACC
#endif

namespace visionaray {

// The process-wide OWL context that device memory (OWL buffers) and,
// later, modules, programs and accels are created on. Created on first
// use, on the first GPU (multi-GPU is not supported). Not destroyed:
// objects that still hold buffers may outlive static destruction, and
// destroying a CUDA context after the CUDA runtime was torn down crashes.
inline OWLContext owlDeviceContext()
{
  static OWLContext context = owlContextCreate(nullptr, 1);
  return context;
}

} // namespace visionaray

#endif // WITH_OWL
