// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// device programs: intersect() with OWL accels traces (dco/OwlAccel.h)
#define VSNRAY_OWL_DEVICE_CODE

// owl
#include <owl/owl_device.h>
#ifndef WITH_CUDA
// OWL without CUDA: our code is compiled as on the host, where it is
// not CUDA code, even if OWL's device headers emulate CUDA
#undef __CUDACC__
#undef __CUDA_ARCH__
#endif
// ours
#include "dco/Instance.h"
#include "dco/OwlAccel.h"

// OWL device programs of DeviceBVH<P>::deviceOwlAccel(): user geometries
// over primitives P, embedded as DeviceBVH_optix_ptx. The programs of a
// primitive type are named <P>Bounds and <P>Intersect (see
// OwlAccelPrograms<P> in DeviceBVH.h)

namespace visionaray::dco {

template <typename P>
__device__ inline void owlAccelBounds(
    const void *geomData, owl::box3f &result, int primID)
{
  const auto &gd = *(const OwlAccelGeomData<P> *)geomData;
  aabb bounds = get_bounds(gd.prims[primID]);
  result = owl::box3f(owl::vec3f(bounds.min.x, bounds.min.y, bounds.min.z),
                      owl::vec3f(bounds.max.x, bounds.max.y, bounds.max.z));
}

template <typename P>
__device__ inline void owlAccelIntersect()
{
  const auto &gd = owl::getProgramData<OwlAccelGeomData<P>>();
  const int primID = optixGetPrimitiveIndex();
  OwlAccelPRD &prd = owl::getPRD<OwlAccelPRD>();

  // only hits closer than the closest one so far count
  Ray ray = prd.ray;
  ray.tmax = optixGetRayTmax();

  hit_record<Ray, primitive<unsigned>> hr;
  if (prd.shadow) {
    ShadowRay shadowRay;
    static_cast<Ray &>(shadowRay) = ray;
    hr = intersect(shadowRay, gd.prims[primID]);
  } else {
    hr = intersect(ray, gd.prims[primID]);
  }

  // accepted only if closer than the closest hit so far
  if (hr.hit && optixReportIntersection(hr.t, 0))
    prd.hr = hr;
}

} // namespace visionaray::dco

// Instances //

OPTIX_BOUNDS_PROGRAM(InstanceBounds)(
    const void *geomData, owl::box3f &result, int primID)
{
  visionaray::dco::owlAccelBounds<visionaray::dco::Instance>(
      geomData, result, primID);
}

OPTIX_INTERSECT_PROGRAM(InstanceIntersect)()
{
  visionaray::dco::owlAccelIntersect<visionaray::dco::Instance>();
}

// Rays that miss leave the PRD's hit record as it is
OPTIX_MISS_PROGRAM(OwlAccelMiss)()
{
}
