// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "DeviceBVH.h"
#include "SpatialField.h"
#include "array/Array1D.h"
#include "array/ObjectArray.h"

namespace visionaray {

struct BlockStructuredField : public SpatialField
{
  BlockStructuredField(VisionarayGlobalState *d);

  void commitParameters() override;
  void finalize() override;

  bool isValid() const override;

  aabb bounds() const override;

  void buildGrid() override;

 private:

  HostDeviceArray<dco::Block> m_blocks{deviceState()};
  HostDeviceArray<float> m_scalars{deviceState()};
  // sampling accel
  DeviceBVH<dco::Block> m_samplingBVH;

  aabb m_bounds;

  struct Parameters
  {
    Parameters(helium::BaseObject *observer)
      : blockOrigins(observer)
      , blockDims(observer)
      , blockLevel(observer)
      , data(observer)
    {}
    helium::ChangeObserverPtr<helium::Array1D> blockOrigins;
    helium::ChangeObserverPtr<helium::Array1D> blockDims;
    helium::ChangeObserverPtr<helium::Array1D> blockLevel;
    helium::ChangeObserverPtr<helium::Array1D> data;
    float3 gridOrigin{0.f, 0.f, 0.f};
    float3 gridSpacing{1.f, 1.f, 1.f};
  } m_params;
};

} // namespace visionaray
