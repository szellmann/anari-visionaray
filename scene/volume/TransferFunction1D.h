// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// ours
#include "Volume.h"
#include "array/Array1D.h"
#include "spatial_field/SpatialField.h"
#include "DeviceTexture.h"

namespace visionaray {

struct TransferFunction1D : public Volume
{
  TransferFunction1D(VisionarayGlobalState *d);
  ~TransferFunction1D() override;

  void commitParameters() override;
  void finalize() override;
  void markFinalized() override;

  bool isValid() const override;

  aabb bounds() const override;

 private:
  void dispatch();

  // Data //

  helium::ChangeObserverPtr<SpatialField> m_field;

  aabb m_bounds;

  box1 m_valueRange{0.f, 1.f};
  float m_unitDistance{1.f};
  float4 m_uniformColor{1.f, 1.f, 1.f, 1.f};
  float m_uniformOpacity{1.f};

  helium::ChangeObserverPtr<Array1D> m_colorData;
  helium::ChangeObserverPtr<Array1D> m_opacityData;

#ifdef WITH_CUDA
  cuda_texture<float4, 1> transFuncTexture;
#elif defined(WITH_HIP)
  hip_texture<float4, 1> transFuncTexture;
#elif defined(WITH_OWL)
  DeviceTexture<float4, 1> transFuncTexture;
#else
  texture<float4, 1> transFuncTexture;
#endif
};

} // namespace visionaray
