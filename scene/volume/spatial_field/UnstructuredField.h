// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "array/Array1D.h"
#include "array/ObjectArray.h"
#include "dco/SpatialField.h"
#include "SpatialField.h"

namespace visionaray {

struct UnstructuredField : public SpatialField
{
  UnstructuredField(VisionarayGlobalState *d);

  void commitParameters() override;
  void finalize() override;

  bool isValid() const override;

  aabb bounds() const override;

  void buildGrid() override;

 private:

  // first order unstructured elements
  HostDeviceArray<dco::UElem> m_elements{deviceState()};
  HostDeviceArray<float4> m_vertices{deviceState()};
  HostDeviceArray<uint64_t> m_indices{deviceState()};

  // vertex-centric voxel grids ("stitcher gridlets")
  HostDeviceArray<dco::UElemGrid> m_grids{deviceState()};
  HostDeviceArray<float> m_gridScalars{deviceState()};

  // sampling accels
#ifdef WITH_CUDA
  cuda_bvh<dco::UElem> m_elementBVH;
  cuda_bvh<dco::UElemGrid> m_gridBVH;
#elif defined(WITH_HIP)
  hip_bvh<dco::UElem> m_elementBVH;
  hip_bvh<dco::UElemGrid> m_gridBVH;
#else
  bvh4<dco::UElem> m_elementBVH;
  bvh4<dco::UElemGrid> m_gridBVH;
#endif

  // shell accel
#ifdef WITH_CUDA
  cuda_bvh<basic_triangle<3,float>> m_shellBVH;
#elif defined(WITH_HIP)
  hip_bvh<basic_triangle<3,float>> m_shellBVH;
#else
  bvh4<basic_triangle<3,float>> m_shellBVH;
#endif
  // for marching
  HostDeviceArray<uint64_t> m_faceNeighbors{deviceState()};
  HostDeviceArray<basic_triangle<3,float>> m_shell{deviceState()};

  struct Parameters
  {
    helium::IntrusivePtr<Array1D> vertexPosition;
    helium::IntrusivePtr<Array1D> vertexData;
    helium::IntrusivePtr<Array1D> index;
    helium::IntrusivePtr<Array1D> cellIndex;
    helium::IntrusivePtr<Array1D> cellType;
    helium::IntrusivePtr<Array1D> cellData;
    // "stitcher" extensions
    helium::IntrusivePtr<ObjectArray> gridData;
    helium::IntrusivePtr<Array1D> gridDomains;
  } m_params;
  anari::DataType m_type{ANARI_UNKNOWN};
};

} // namespace visionaray
