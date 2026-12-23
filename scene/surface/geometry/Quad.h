// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "DeviceArray.h"
#include "DeviceBVH.h"
#include "Geometry.h"

namespace visionaray {

struct Quad : public Geometry
{
  Quad(VisionarayGlobalState *s);

  void commitParameters() override;
  void finalize() override;

 private:

  DeviceBVH<basic_triangle<3,float>> m_BVH;

  helium::ChangeObserverPtr<Array1D> m_index;
  helium::ChangeObserverPtr<Array1D> m_vertexPosition;
  helium::ChangeObserverPtr<Array1D> m_vertexNormal, m_faceVaryingNormal;
  helium::ChangeObserverPtr<Array1D> m_vertexTangent, m_faceVaryingTangent;
  std::array<helium::IntrusivePtr<Array1D>, 5>
      m_vertexAttributes, m_faceVaryingAttributes;

  HostDeviceArray<basic_triangle<3, float>> m_triangles{deviceState()};
  HostDeviceArray<uint4> vindex{deviceState()};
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
