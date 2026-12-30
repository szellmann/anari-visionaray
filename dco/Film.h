// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "dco/common.h"

namespace visionaray::dco {

// Film, from exposure to the projected print. Black-and-white film is treated
// like color film where all three layers are the same //

struct Film
{
  enum { CurveSize = 256 };

  // Densities of the developed negative over log10 of the exposure in lux
  // seconds, for minLogH to maxLogH; null if there is no film. The elements are
  // for the layers that are sensitive to red, green and blue
  const float3 *curve;
  float minLogH, maxLogH;
  mat3 exposure; // of the layers in lux seconds, from linear RGB
  bool color; // else, all layers are the same

  // Densities of the print, over those of the negative from 0 to PrintRange
  enum { PrintRange = 4 };
  const float3 *printCurve;
  mat3 printColor; // linear RGB, from the transmittances of the print

  // Grain: rms of the density over an area of 1 um^2, for a density of 1. It is
  // the same all over clumps of the grain size
  float3 granularity;
  float grainSize; // um
  float pixelSize; // um on the film
  int frame; // each has its own grain; -1: set by the frame

  // Scratches in the emulsion of the negative, 0 (none) to 1
  float scratches;
  float frameHeight; // um on the film

  // Halation: light that passes the emulsion, and is reflected by the back of
  // the film base
  float3 halation; // the fraction of the light that comes back
  float baseThickness; // um

  // Exposure in lux seconds
  VSNRAY_FUNC
  inline float3 expose(float4 color) const
  {
    return max(exposure * color.xyz(), float3(0.f));
  }

  // How much of the reflected light arrives at a distance (in um), relative to
  // directly below, for light that the emulsion scatters evenly
  VSNRAY_FUNC
  inline float halationWeight(float distance) const
  {
    const float d = distance / (2.f*baseThickness);
    const float cosSqr = 1.f / (1.f + d*d);
    // Total internal reflection, for a refractive index of 1.5; 4% otherwise
    const float reflectance = cosSqr < 1.f - 1.f/(1.5f*1.5f) ? 1.f : .04f;
    return reflectance * cosSqr * cosSqr;
  }

  VSNRAY_FUNC
  inline float4 develop(float3 H, float alpha, int x, int y) const
  {
    const float clump = fmaxf(grainSize, pixelSize);
    const float scratch
        = scratches > 0.f ? scratchedOff(x * pixelSize, y * pixelSize) : 0.f;

    float3 transmittance;
    float density = 0.f;
    for (int c=0; c<3; ++c) {
      if (c == 0 || color) {
        const float logH = log10f(fmaxf(H[c], 1e-10f));
        density = lookup(curve, c, (logH-minLogH) / (maxLogH-minLogH));

        if (granularity[c] > 0.f) {
          density += granularity[c] / clump
              * sqrtf(fmaxf(density-curve[0][c], 0.f))
              * grainNoise(x * pixelSize/clump, y * pixelSize/clump, c);
        }

        density *= 1.f - scratch;
      }
      transmittance[c] = powf(10.f, -lookup(printCurve, c, density / PrintRange));
    }
    return float4(max(printColor * transmittance, float3(0.f)), alpha);
  }

  // Linear interpolation, for a position from 0 to 1
  VSNRAY_FUNC
  static inline float lookup(const float3 *values, int c, float pos)
  {
    const float f = fminf(fmaxf(pos, 0.f), 1.f) * (CurveSize-1);
    const int i = min(int(f), CurveSize-2);
    return lerp_r(values[i][c], values[i+1][c], f-i);
  }

  // Fraction of the emulsion that is missing in a pixel at a position in um.
  // Grit in the camera or the lab stays in place while the film passes, so
  // scratches run along the film, over many frames
  VSNRAY_FUNC
  inline float scratchedOff(float x, float y) const
  {
    // At most one scratch in each lane
    const float laneWidth = 1500.f;
    const int lane = int(x / laneWidth);
    const unsigned laneHash = hash(unsigned(lane) + 0x5c7a7c4u);
    const unsigned duration = 100 + laneHash % 300; // frames
    const unsigned seed = hash(laneHash + (unsigned(frame) + laneHash % duration) / duration);
    if (uniform(seed) >= .5f * scratches)
      return 0.f;

    // Down the film; the next frame is below this one
    const float v = fminf(fmaxf(1.f - y/frameHeight, 0.f), 1.f);
    const float wobble = 40.f * (alongFilm(seed+1, v, 1) - .5f);
    const float pressure = alongFilm(seed+2, v, 5);

    const float center = laneWidth * (lane + .1f + .8f * uniform(seed+3)) + wobble;
    const float width = 5.f + 30.f * uniform(seed+4) * pressure;
    const float depth = fminf((.3f + scratches) * 1.5f * pressure, 1.f);
    const float overlap = fminf(center + .5f*width, x + pixelSize)
        - fmaxf(center - .5f*width, x);
    return depth * fminf(fmaxf(overlap / pixelSize, 0.f), 1.f);
  }

  // Smooth random numbers from 0 to 1, a few per frame, that continue in the
  // next frame
  VSNRAY_FUNC
  inline float alongFilm(unsigned seed, float v, int numPerFrame) const
  {
    const float f = v * numPerFrame;
    const int i = min(int(f), numPerFrame-1);
    const unsigned n = unsigned(frame) * numPerFrame + i;
    const float t = f-i;
    return lerp_r(uniform(hash(seed) + n), uniform(hash(seed) + n+1),
        t*t * (3.f - 2.f*t));
  }

  VSNRAY_FUNC
  static inline float uniform(unsigned seed)
  {
    return (hash(seed) >> 8) / 16777216.f;
  }

  // Normally distributed numbers on a grid, interpolated in between so that the
  // variance stays 1
  VSNRAY_FUNC
  inline float grainNoise(float x, float y, int layer) const
  {
    const int ix = int(x), iy = int(y);
    const float fx = x-ix, fy = y-iy;
    const float wx[] = { 1.f-fx, fx }, wy[] = { 1.f-fy, fy };
    float sum = 0.f, sumSqr = 0.f;
    for (int j=0; j<2; ++j) {
      for (int i=0; i<2; ++i) {
        const float w = wx[i] * wy[j];
        if (w == 0.f) continue;
        sum += w * grainNormal(ix+i, iy+j, layer);
        sumSqr += w*w;
      }
    }
    return sum / sqrtf(sumSqr);
  }

  VSNRAY_FUNC
  inline float grainNormal(int x, int y, int layer) const
  {
    const unsigned h1 = hash(hash(hash(unsigned(x) + (unsigned(layer) << 24)) + unsigned(y))
        + unsigned(frame));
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
