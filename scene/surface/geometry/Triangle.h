// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "DeviceArray.h"
#include "DeviceBVH.h"
#include "Geometry.h"

namespace visionaray {

struct Triangle : public Geometry
{
  Triangle(VisionarayGlobalState *s);

  float surfaceArea() const override;

  void commitParameters() override;
  void finalize() override;

 private:

  DeviceBVH<dco::Triangle> m_BVH;
  float m_surfaceArea{0.f};

  helium::ChangeObserverPtr<Array1D> m_index;
  helium::ChangeObserverPtr<Array1D> m_vertexPosition;
  helium::ChangeObserverPtr<Array1D> m_vertexNormal, m_faceVaryingNormal;
  helium::ChangeObserverPtr<Array1D> m_vertexTangent, m_faceVaryingTangent;
  std::array<helium::IntrusivePtr<Array1D>, 5>
      m_vertexAttributes, m_faceVaryingAttributes;

  HostDeviceArray<dco::Triangle> m_triangles{deviceState()};
  HostDeviceArray<uint3> vindex{deviceState()};
  HostDeviceArray<float3> vnormals{deviceState()};
  HostDeviceArray<float3> fvnormals{deviceState()};
  HostDeviceArray<float4> vtangents{deviceState()};
  HostDeviceArray<float4> fvtangents{deviceState()};
  HostDeviceArray<uint8_t> vattributes[5]{
      deviceState(), deviceState(), deviceState(), deviceState(), deviceState()};
  HostDeviceArray<uint8_t> fvattributes[5]{
      deviceState(), deviceState(), deviceState(), deviceState(), deviceState()};
};

} // namespace visionaray
