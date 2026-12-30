// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// visionaray
#include "visionaray/detail/color_conversion.h"
#include "visionaray/texture/texture.h"
// ours
#include "dco/common.h"
#include "dco/Film.h"

namespace visionaray {

// ScreenSample //

struct ScreenSample
{
  int x, y;
  int frameID;
  uint2 frameSize;
  Random random;

  inline VSNRAY_FUNC bool debug() {
#if 1
    return x == frameSize.x/2 && y == frameSize.y/2;
#else
    return false;
#endif
  }
};

// PixelSample //

struct PixelSample
{
  float4 color;
  float depth;
  float3 Ng;
  float3 Ns;
  float3 albedo;
  float4 motionVec;
  uint32_t primId{~0u};
  uint32_t objId{~0u};
  uint32_t instId{~0u};
};

// Helper functions ///////////////////////////////////////////////////////////

VSNRAY_FUNC
static uint32_t cvt_uint32(const float &f)
{
  return static_cast<uint32_t>(255.f * std::clamp(f, 0.f, 1.f));
}

VSNRAY_FUNC
static uint32_t cvt_uint32(const float4 &v)
{
  return (cvt_uint32(v.x) << 0) | (cvt_uint32(v.y) << 8)
      | (cvt_uint32(v.z) << 16) | (cvt_uint32(v.w) << 24);
}

VSNRAY_FUNC
static uint32_t cvt_uint32_srgb(const float4 &v)
{
  return cvt_uint32(float4(linear_to_srgb(v.xyz()), v.w));
}


namespace dco {

// Frame //

struct Frame
{
  unsigned frameID;
  unsigned frameCounter;
  uint2 size;
  float2 invSize;
  bool stochasticRendering;

  anari::DataType colorType;
  anari::DataType depthType;
  anari::DataType normalType;
  anari::DataType albedoType;
  anari::DataType primIdType;
  anari::DataType objIdType;
  anari::DataType instIdType;

  uint32_t *pixelBuffer;
  float *depthBuffer;
  float3 *normalBuffer;
  float3 *albedoBuffer;
  float4 *motionVecBuffer;
  uint32_t *primIdBuffer;
  uint32_t *objIdBuffer;
  uint32_t *instIdBuffer;
  float4 *accumBuffer;
  struct LightTile *lightTiles; // optional
  Film film; // of the camera

  // Exposure of the film in larger cells, before and after halation; optional
  struct {
    float3 *in, *out;
    int2 size;
    int cellSize; // in pixels
  } halation;

  struct {
    bool enabled;
    float alpha;
    int accumID;
    float4 *currBuffer;
    float4 *prevBuffer;
    float3 *currAlbedoBuffer;
    float3 *prevAlbedoBuffer;
    // For the a-trous filter; albedo is resolved like color, so that dividing
    // by it also works at edges
    int filterLevels;
    float filterSigma;
    float4 *currResolvedAlbedoBuffer;
    float4 *prevResolvedAlbedoBuffer;
    float4 *normalDepthBuffer;
    float4 *filterBuffers[2];
    // Not hardware textures, these don't support CardinalSpline
    texture_ref<float4, 2> history;
    texture_ref<float4, 2> albedoHistory;
  } taa;

  VSNRAY_FUNC
  inline PixelSample pixelSample(int x, int y) const
  {
    const auto idx = y * size.x + x;

    PixelSample s;

    if (accumBuffer)
      s.color = accumBuffer[idx];
    if (taa.enabled) {
      if (taa.currAlbedoBuffer)
        s.albedo = taa.currAlbedoBuffer[idx];
    } else {
      if (albedoBuffer)
        s.albedo = albedoBuffer[idx];
    }

    if (depthBuffer)
      s.depth = depthBuffer[idx];
    if (normalBuffer)
      s.Ns = normalBuffer[idx];
    if (motionVecBuffer)
      s.motionVec = motionVecBuffer[idx];
    if (primIdBuffer)
      s.primId = primIdBuffer[idx];
    if (objIdBuffer)
      s.objId = objIdBuffer[idx];
    if (instIdBuffer)
      s.instId = instIdBuffer[idx];

    return s;
  }

  VSNRAY_FUNC
  inline PixelSample accumSample(int x, int y, int accumID, PixelSample s) const
  {
    const auto idx = y * size.x + x;

    if (taa.enabled && accumID > 0) {
      // Nothing moved: accumulate. The history counts as the 1/alpha samples
      // it's roughly worth, for a smooth transition
      float alpha = 1.f / (accumID + 1.f/taa.alpha);
      taa.currBuffer[idx] = (1-alpha)*taa.prevBuffer[idx] + alpha*s.color;
      s.color = taa.currBuffer[idx];
      if (taa.filterLevels > 0) {
        taa.currResolvedAlbedoBuffer[idx] = (1-alpha)*taa.prevResolvedAlbedoBuffer[idx]
            + alpha*float4(taa.currAlbedoBuffer[idx],1.f);
      }
    } else if (taa.enabled) {
      int2 prevID = int2(floor(float2(x,y) + motionVecBuffer[idx].xy() + float2(0.5f)));

      float3 currAlbedo = taa.currAlbedoBuffer[idx];

      // At edges, jittered samples alternate between the surfaces; so only
      // reject the history if the albedo isn't found in the neighborhood
      float albedoDiff = FLT_MAX;
      for (int j=-1; j<=1; ++j) {
        for (int i=-1; i<=1; ++i) {
          int2 nID = clamp(prevID + int2(i,j), int2(0), int2(size)-int2(1));
          float3 prevAlbedo = taa.prevAlbedoBuffer[nID.y * size.x + nID.x];
          albedoDiff = fminf(albedoDiff, length(currAlbedo - prevAlbedo));
        }
      }

      float alpha = taa.alpha;

      float prevX = x + motionVecBuffer[idx].x;
      float prevY = y + motionVecBuffer[idx].y;

      bool outOfBounds = prevX < 0.f || prevX >= (float)size.x ||
                         prevY < 0.f || prevY >= (float)size.y;

      if (outOfBounds || albedoDiff > 0.05f) {
        alpha = 1.f;
      }

      float2 texCoord((prevX+0.5f)/size.x, (prevY+0.5f)/size.y);
      float4 history = tex2D(taa.history, texCoord);

      // Limit the history to the colors of the new samples in the neighborhood
      // (with TAA, accumBuffer stores these)
      float4 minColor(FLT_MAX), maxColor(-FLT_MAX);
      for (int j=-1; j<=1; ++j) {
        for (int i=-1; i<=1; ++i) {
          int2 nID = clamp(int2(x+i,y+j), int2(0), int2(size)-int2(1));
          float4 color = accumBuffer[nID.y * size.x + nID.x];
          minColor = min(minColor, color);
          maxColor = max(maxColor, color);
        }
      }
      history = clamp(history, minColor, maxColor);

      // Don't blend with rejected history, it might be NaN
      taa.currBuffer[idx] = alpha == 1.f
          ? s.color : (1-alpha)*history + alpha*s.color;
      s.color = taa.currBuffer[idx];

      if (taa.filterLevels > 0) {
        float4 minAlbedo(FLT_MAX), maxAlbedo(-FLT_MAX);
        for (int j=-1; j<=1; ++j) {
          for (int i=-1; i<=1; ++i) {
            int2 nID = clamp(int2(x+i,y+j), int2(0), int2(size)-int2(1));
            float4 albedo(taa.currAlbedoBuffer[nID.y * size.x + nID.x],1.f);
            minAlbedo = min(minAlbedo, albedo);
            maxAlbedo = max(maxAlbedo, albedo);
          }
        }
        float4 albedoHistory = clamp(
            tex2D(taa.albedoHistory, texCoord), minAlbedo, maxAlbedo);
        taa.currResolvedAlbedoBuffer[idx]
            = (1-alpha)*albedoHistory + alpha*float4(currAlbedo,1.f);
      }
    } else if (stochasticRendering) {
      float alpha = 1.f / (accumID+1);
      // Don't blend with the old value on reset, it might be NaN
      accumBuffer[idx] = accumID == 0
          ? s.color : (1-alpha)*accumBuffer[idx] + alpha*s.color;
      s.color = accumBuffer[idx];
    } else if (film.curve) {
      accumBuffer[idx] = s.color;
    }

    return s;
  }

  VSNRAY_FUNC
  inline float4 filterAlbedo(int x, int y) const
  {
    float4 albedo = taa.currResolvedAlbedoBuffer[y * size.x + x];
    return float4(max(albedo.xyz(), float3(.02f)), 1.f);
  }

  // One level of an edge-avoiding a-trous filter (Dammertz et al. 2010), on
  // colors divided by albedo
  VSNRAY_FUNC
  inline float4 filterSample(int x, int y, int level) const
  {
    const float4 *in = taa.filterBuffers[level & 1];
    const auto idx = y * size.x + x;
    const float4 color = in[idx];
    const float4 nd = taa.normalDepthBuffer[idx];

    if (nd.w >= 1e30f) // background
      return color;

    auto inside = [&](int X, int Y) {
      return X >= 0 && Y >= 0 && X < (int)size.x && Y < (int)size.y;
    };

    // Depth slope (the smaller one, to ignore edges), and local brightness
    float2 slope(FLT_MAX);
    float brightness = 0.f, sumB = 0.f;
    for (int j=-1; j<=1; ++j) {
      for (int i=-1; i<=1; ++i) {
        if (!inside(x+i,y+j)) continue;
        const auto nID = (y+j) * size.x + x+i;
        const float depth = taa.normalDepthBuffer[nID].w;
        if (depth >= 1e30f) continue;
        if (i != 0 && j == 0) slope.x = fminf(slope.x, fabsf(depth-nd.w));
        if (i == 0 && j != 0) slope.y = fminf(slope.y, fabsf(depth-nd.w));
        const float w = (2-abs(i)) * (2-abs(j));
        brightness += w * rgb_to_luminance(in[nID].xyz());
        sumB += w;
      }
    }
    if (slope.x == FLT_MAX) slope.x = 0.f;
    if (slope.y == FLT_MAX) slope.y = 0.f;

    const float sigma = taa.filterSigma * brightness/sumB + 1e-4f;
    const float luminance = rgb_to_luminance(color.xyz());
    const int step = 1<<level;

    const float kernel[3] = {1.f, 2.f/3.f, 1.f/6.f}; // B3 spline

    float3 sum = color.xyz();
    float sumW = 1.f;
    for (int j=-2; j<=2; ++j) {
      for (int i=-2; i<=2; ++i) {
        if ((i == 0 && j == 0) || !inside(x+i*step,y+j*step)) continue;
        const auto nID = (y+j*step) * size.x + x+i*step;
        const float4 c = in[nID];
        const float4 n = taa.normalDepthBuffer[nID];
        if (n.w >= 1e30f) continue;
        const float maxDepthDiff
            = 2.f * step * (slope.x*abs(i) + slope.y*abs(j)) + 1e-3f*nd.w;
        const float w = kernel[abs(i)] * kernel[abs(j)]
            * expf(-fabsf(rgb_to_luminance(c.xyz())-luminance) / sigma
                   -fabsf(n.w-nd.w) / maxDepthDiff
                   -16.f * fmaxf(0.f, 1.f-dot(n.xyz(),nd.xyz())));
        if (!(w > 0.f)) continue; // or NaN
        sum += w * c.xyz();
        sumW += w;
      }
    }
    return float4(sum/sumW, color.w);
  }

  VSNRAY_FUNC
  inline float3 filmExposure(int x, int y, float4 color) const
  {
    const float3 H = film.expose(color);
    if (!halation.out)
      return H;

    const float2 pos = clamp((float2(x,y) + .5f) / float(halation.cellSize) - .5f,
        float2(0.f), float2(halation.size - int2(1)));
    const int2 p0 = int2(pos), p1 = min(p0 + int2(1), halation.size - int2(1));
    const float2 f = pos - float2(p0);
    const float3 *row0 = halation.out + p0.y * halation.size.x;
    const float3 *row1 = halation.out + p1.y * halation.size.x;
    const float3 reflected = lerp_r(lerp_r(row0[p0.x], row0[p1.x], f.x),
        lerp_r(row1[p0.x], row1[p1.x], f.x), f.y);
    // The measured speed of the film includes it
    return (H + film.halation * reflected) / (float3(1.f) + film.halation);
  }

  VSNRAY_FUNC
  inline void gatherExposure(int x, int y) const
  {
    float3 sum(0.f);
    int n = 0;
    for (int j=y*halation.cellSize; j<min((y+1)*halation.cellSize, int(size.y)); ++j) {
      for (int i=x*halation.cellSize; i<min((x+1)*halation.cellSize, int(size.x)); ++i) {
        sum += film.expose(accumulatedColor(i, j));
        ++n;
      }
    }
    halation.in[y * halation.size.x + x] = sum / float(n);
  }

  VSNRAY_FUNC
  inline void reflectExposure(int x, int y) const
  {
    const float cell = halation.cellSize * film.pixelSize;
    const int radius = int(ceilf(5.5f*film.baseThickness/cell));
    float3 sum(0.f);
    float sumW = 0.f;
    for (int j=-radius; j<=radius; ++j) {
      for (int i=-radius; i<=radius; ++i) {
        const float w = film.halationWeight(cell * sqrtf(float(i*i + j*j)));
        sumW += w;
        const int2 p(x+i, y+j);
        if (p.x >= 0 && p.y >= 0 && p.x < halation.size.x && p.y < halation.size.y)
          sum += w * halation.in[p.y * halation.size.x + p.x];
      }
    }
    halation.out[y * halation.size.x + x] = sum / sumW;
  }

  VSNRAY_FUNC
  inline float4 accumulatedColor(int x, int y) const
  {
    return (taa.enabled ? taa.currBuffer : accumBuffer)[y * size.x + x];
  }

  VSNRAY_FUNC
  inline void toneMap(int x, int y, PixelSample s) const
  {
    const auto idx = y * size.x + x;

    switch (colorType) {
    case ANARI_UFIXED8_VEC4: {
      pixelBuffer[idx] = cvt_uint32(s.color);
      break;
    }
    case ANARI_UFIXED8_RGBA_SRGB: {
      pixelBuffer[idx] = cvt_uint32_srgb(s.color);
      break;
    }
    case ANARI_FLOAT32_VEC4: {
      ((float4 *)pixelBuffer)[idx] = s.color;
      break;
    }
    default:
      break;
    }
  }

  VSNRAY_FUNC
  inline void develop(int x, int y, PixelSample s) const
  {
    if (film.curve)
      s.color = film.develop(filmExposure(x, y, s.color), s.color.w, x, y);
    toneMap(x, y, s);
  }

  // Passes that taaPass() also does, for the film
  enum { DevelopPass = -1, GatherExposurePass = -2, ReflectExposurePass = -3 };

  // TAA runs after rendering: pass 0 resolves the new samples, the others are
  // the levels of the a-trous filter. Only the displayed image is filtered,
  // not the history, so that accumulation converges
  VSNRAY_FUNC
  inline void taaPass(int x, int y, int pass) const
  {
    PixelSample s;
    if (pass == DevelopPass) {
      s.color = accumulatedColor(x, y);
      develop(x, y, s);
      return;
    } else if (pass < 0) {
      if (x >= halation.size.x || y >= halation.size.y)
        return;
      if (pass == GatherExposurePass)
        gatherExposure(x, y);
      else
        reflectExposure(x, y);
      return;
    }

    if (pass == 0)
      s = accumSample(x, y, taa.accumID, pixelSample(x, y));
    else
      s.color = filterSample(x, y, pass-1);

    if (taa.filterLevels > 0) {
      if (pass == 0)
        s.color = s.color / filterAlbedo(x, y);
      if (pass < taa.filterLevels) {
        taa.filterBuffers[pass & 1][y * size.x + x] = s.color;
        return;
      }
      s.color = s.color * filterAlbedo(x, y);
    }
    develop(x, y, s);
  }

  VSNRAY_FUNC
  inline void fillGBuffer(int x, int y, int accumID, PixelSample s) const
  {
    const auto idx = y * size.x + x;

    if (motionVecBuffer)
      motionVecBuffer[idx] = s.motionVec;
    if (taa.enabled)
      accumBuffer[idx] = s.color;
    if (taa.currAlbedoBuffer)
      taa.currAlbedoBuffer[idx] = s.albedo;
    if (taa.enabled && taa.filterLevels > 0) {
      const bool background = max_element(s.albedo) <= 0.f; // or a light
      taa.normalDepthBuffer[idx]
          = background ? float4(0.f,0.f,0.f,1e31f) : float4(s.Ns,s.depth);
    }

    // for the remaining values, only update if
    // depth is closer than the previous sample
    if (accumID > 0 && (!depthBuffer || s.depth > depthBuffer[idx]))
      return;

    if (depthBuffer)
      depthBuffer[idx] = s.depth;
    if (normalBuffer)
      normalBuffer[idx] = s.Ns;
    if (albedoBuffer)
      albedoBuffer[idx] = s.albedo;
    if (primIdBuffer)
      primIdBuffer[idx] = s.primId;
    if (objIdBuffer)
      objIdBuffer[idx] = s.objId;
    if (instIdBuffer)
      instIdBuffer[idx] = s.instId;
  }

  VSNRAY_FUNC
  inline void writeSample(int x, int y, int accumID, PixelSample s) const
  {
    fillGBuffer(x, y, accumID, s);
    toneMap(x, y, accumSample(x, y, accumID, s));
  }
};

VSNRAY_FUNC
inline Frame createFrame()
{
  Frame frame;
  memset(&frame,0,sizeof(frame));
  frame.frameID = UINT_MAX;
  frame.colorType = ANARI_UNKNOWN;
  frame.depthType = ANARI_UNKNOWN;
  frame.normalType = ANARI_UNKNOWN;
  frame.albedoType = ANARI_UNKNOWN;
  frame.primIdType = ANARI_UNKNOWN;
  frame.objIdType = ANARI_UNKNOWN;
  frame.instIdType = ANARI_UNKNOWN;
  frame.taa.alpha = 0.3f;
  return frame;
}

} // namespace dco
} // namespace visionaray
