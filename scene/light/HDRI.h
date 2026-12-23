// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

//ours
#include "array/Array2D.h"
#include "common.h"
#include "DeviceArray.h"
#include "DeviceTexture.h"
#include "Light.h"

namespace visionaray {

struct HDRI : public Light
{
  HDRI(VisionarayGlobalState *s);
  ~HDRI() override;

  void commitParameters() override;
  void finalize() override;

 private:
  float3 m_up{0.f, 0.f, 1.f};
  float3 m_direction{1.f, 0.f, 0.f};
  helium::IntrusivePtr<Array2D> m_radiance;
  float m_scale{1.f};

#ifdef WITH_CUDA
  cuda_texture<float4, 2> m_radianceTexture;
#elif defined(WITH_HIP)
  hip_texture<float4, 2> m_radianceTexture;
#elif defined(WITH_OWL)
  DeviceTexture<float4, 2> m_radianceTexture;
#else
  texture<float4, 2> m_radianceTexture;
#endif
  HostDeviceArray<float> m_cdfRows{deviceState()};
  HostDeviceArray<float> m_cdfLastCol{deviceState()};
};

} // namespace visionaray
