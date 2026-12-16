// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifdef WITH_OWL

// owl
#include <owl/owl.h>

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
