// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifdef WITH_OWL

// std
#include <mutex>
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

// Programs, pipeline and SBT are built for the whole context. Code that
// adds modules, programs or geometry types calls owlProgramsChanged(),
// code that changes geometries owlSBTChanged(); before a launch,
// owlPrepareLaunch() rebuilds what is outdated
struct OwlBuildState
{
  std::mutex mtx;
  bool programs{true};
  bool pipeline{true};
  bool sbt{true};
};

inline OwlBuildState &owlBuildState()
{
  static OwlBuildState state;
  return state;
}

inline void owlProgramsChanged()
{
  OwlBuildState &s = owlBuildState();
  std::unique_lock<std::mutex> l(s.mtx);
  s.programs = s.pipeline = s.sbt = true;
}

inline void owlSBTChanged()
{
  OwlBuildState &s = owlBuildState();
  std::unique_lock<std::mutex> l(s.mtx);
  s.sbt = true;
}

// bounds programs must be built before user geometry accels are
inline void owlBuildProgramsIfChanged()
{
  OwlBuildState &s = owlBuildState();
  std::unique_lock<std::mutex> l(s.mtx);
  if (s.programs) {
    owlBuildPrograms(owlDeviceContext());
    s.programs = false;
  }
}

inline void owlPrepareLaunch()
{
  OwlBuildState &s = owlBuildState();
  std::unique_lock<std::mutex> l(s.mtx);
  OWLContext context = owlDeviceContext();
  if (s.programs)
    owlBuildPrograms(context);
  if (s.pipeline)
    owlBuildPipeline(context);
  if (s.sbt)
    owlBuildSBT(context);
  s.programs = s.pipeline = s.sbt = false;
}

} // namespace visionaray

#endif // WITH_OWL
