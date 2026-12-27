// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// device programs: intersect() with OWL accels traces (dco/OwlAccel.h)
#define VSNRAY_OWL_DEVICE_CODE

// owl
#include <owl/owl_device.h>
#ifndef WITH_CUDA
// OWL without CUDA: our code is compiled as on the host, where it is
// not CUDA code, even if OWL's device headers emulate CUDA
#undef __CUDACC__
#undef __CUDA_ARCH__
#endif
// ours
#include "renderer/Raycast_kernel.h"

// OWL device programs of the Raycast renderer, embedded as
// Raycast_optix_ptx

extern "C" __constant__ visionaray::OwlLaunchParams optixLaunchParams;

OPTIX_RAYGEN_PROGRAM(renderLightTiles)()
{
  const visionaray::OwlLaunchParams &lp = optixLaunchParams;
  const owl::vec2i index = owl::getLaunchIndex();

  visionaray::renderLightTile(index.x, index.y,
                              lp.frame.size,
                              lp.worldID,
                              lp.onDevice,
                              lp.rendererState,
                              lp.frame,
                              lp.cam);
}

OPTIX_RAYGEN_PROGRAM(renderFrame)()
{
  const visionaray::OwlLaunchParams &lp = optixLaunchParams;
  const owl::vec2i index = owl::getLaunchIndex();
  const owl::vec2i dims = owl::getLaunchDims();

  visionaray::renderPixelRaycast(index.x, index.y,
                                 visionaray::uint2(dims.x, dims.y),
                                 lp.worldID,
                                 lp.frameID,
                                 lp.onDevice,
                                 lp.rendererState,
                                 lp.frame,
                                 lp.cam);
}
