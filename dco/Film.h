// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "dco/common.h"

namespace visionaray::dco {

// Black-and-white film, from exposure to the projected print //

struct Film
{
  enum { CurveSize = 256 };

  // Density of the developed negative over log10 of the exposure in lux seconds,
  // for minLogH to maxLogH; null if there is no film
  const float *curve;
  float minLogH, maxLogH;
  float3 exposure; // lux seconds per unit of radiance, for red, green and blue

  // The print film: an S-curve over the light that comes through the negative
  float printMaxDensity, printSlope, printLight;

  // Grain: rms of the density over an area of 1 um^2, for a density of 1. It is
  // the same all over clumps of the grain size
  float granularity;
  float grainSize; // um
  float pixelSize; // um on the film
  int frame; // each has its own grain; -1: set by the frame

  VSNRAY_FUNC
  inline float4 develop(float4 color, int x, int y) const
  {
    const float H = dot(color.xyz(), exposure);
    const float logH = log10f(fmaxf(H, 1e-10f));
    const float f = fminf(fmaxf((logH-minLogH)/(maxLogH-minLogH), 0.f), 1.f)
        * (CurveSize-1);
    const int i = min(int(f), CurveSize-2);
    float density = lerp_r(curve[i], curve[i+1], f-i);

    if (granularity > 0.f) {
      const float clump = fmaxf(grainSize, pixelSize);
      density += granularity / clump * sqrtf(fmaxf(density-curve[0], 0.f))
          * grainNoise(x * pixelSize/clump, y * pixelSize/clump);
    }

    return float4(float3(print(density)), color.w);
  }

  // Transmittance of the print, for a density of the negative
  VSNRAY_FUNC
  inline float print(float density) const
  {
    return powf(10.f, -printMaxDensity
        / (1.f + powf(10.f, -printSlope * (printLight-density))));
  }

  // Normally distributed numbers on a grid, interpolated in between so that the
  // variance stays 1
  VSNRAY_FUNC
  inline float grainNoise(float x, float y) const
  {
    const int ix = int(x), iy = int(y);
    const float fx = x-ix, fy = y-iy;
    const float wx[] = { 1.f-fx, fx }, wy[] = { 1.f-fy, fy };
    float sum = 0.f, sumSqr = 0.f;
    for (int j=0; j<2; ++j) {
      for (int i=0; i<2; ++i) {
        const float w = wx[i] * wy[j];
        if (w == 0.f) continue;
        sum += w * grainNormal(ix+i, iy+j);
        sumSqr += w*w;
      }
    }
    return sum / sqrtf(sumSqr);
  }

  VSNRAY_FUNC
  inline float grainNormal(int x, int y) const
  {
    const unsigned h1 = hash(hash(hash(unsigned(x)) + unsigned(y)) + unsigned(frame));
    const unsigned h2 = hash(h1);
    const float u1 = ((h1 >> 8) + 1) / 16777217.f, u2 = (h2 >> 8) / 16777216.f;
    return sqrtf(-2.f * logf(u1)) * cosf(constants::two_pi<float>() * u2);
  }

  VSNRAY_FUNC
  static inline unsigned hash(unsigned v) // PCG
  {
    v = v * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (v >> 22u) ^ v;
  }
};

} // namespace visionaray::dco
