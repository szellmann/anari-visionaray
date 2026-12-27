// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "dco/common.h"

namespace visionaray::dco {

// Black-and-white film, from exposure to the projected print //

struct Film
{
  enum { CurveSize = 256 };

  // Transmittance of the print over log10 of the exposure in lux seconds,
  // for minLogH to maxLogH; null if there is no film
  const float *curve;
  float minLogH, maxLogH;
  float3 exposure; // lux seconds per unit of radiance, for red, green and blue

  VSNRAY_FUNC
  inline float4 develop(float4 color) const
  {
    const float H = dot(color.xyz(), exposure);
    const float logH = log10f(fmaxf(H, 1e-10f));
    const float x = fminf(fmaxf((logH-minLogH)/(maxLogH-minLogH), 0.f), 1.f)
        * (CurveSize-1);
    const int i = min(int(x), CurveSize-2);
    return float4(float3(lerp_r(curve[i], curve[i+1], x-i)), color.w);
  }
};

} // namespace visionaray::dco
