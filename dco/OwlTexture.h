// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#if defined(WITH_OWL) && !defined(WITH_CUDA)

// owl
#include <owl/owl.h>
// visionaray
#include "visionaray/math/math.h"

namespace visionaray {

// View of an OwlTexture2D (DeviceTexture.h)
struct OwlTexture2DRef
{
  cudaTextureObject_t handle;

  VSNRAY_FUNC
  explicit operator bool() const
  {
    return handle != 0;
  }
};

VSNRAY_FUNC
inline vec4 tex2D(const OwlTexture2DRef &tex, const vec2 &coord)
{
  const ::float4 v = ::tex2D<::float4>(tex.handle, coord.x, coord.y);
  return vec4(v.x, v.y, v.z, v.w);
}

} // namespace visionaray

#endif
