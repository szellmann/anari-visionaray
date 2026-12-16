// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifdef WITH_OWL

// std
#include <cfloat>
#include <cstdint>
#include <type_traits>
// owl
#include "OwlContext.h"
#ifdef VSNRAY_OWL_DEVICE_CODE
#include <owl/owl_device.h>
#endif
// ours
#include "dco/common.h"

namespace visionaray::dco {

// OWL accel over primitives of type P (see DeviceBVH<P>::deviceOwlAccel()),
// as device-copyable ref; intersect() traverses it with optixTrace()
template <typename P>
struct OwlAccelRef
{
  OptixTraversableHandle handle{0};
  unsigned numPrims{0};

  VSNRAY_FUNC unsigned num_primitives() const
  { return numPrims; }
};

// Geometry data (SBT record) of the user geometry over primitives P
template <typename P>
struct OwlAccelGeomData
{
  const P *prims;
};

// Per-ray data of traces into OWL accels: the ray (incl. its
// intersection mask and prd) and the closest hit found so far
struct OwlAccelPRD
{
  Ray ray;
  bool shadow;
  hit_record<Ray, primitive<unsigned>> hr;
};

// Closest hit, as with Visionaray BVHs; shadow rays are passed on to
// the primitives' intersect() as ShadowRays. Only device programs trace
// (VSNRAY_OWL_DEVICE_CODE); host code compiles this, but never calls it
template <typename RayType, typename P>
VSNRAY_FUNC
inline hit_record<Ray, primitive<unsigned>> intersect(
    const RayType &ray, const OwlAccelRef<P> &accel)
{
  OwlAccelPRD prd;
  prd.ray = ray;
  prd.shadow = std::is_same<RayType, ShadowRay>::value;
  prd.hr.hit = false;
  prd.hr.t = FLT_MAX;

#ifdef VSNRAY_OWL_DEVICE_CODE
  uint32_t p0, p1;
  owl::packPointer(&prd, p0, p1);
  optixTrace(accel.handle,
             ::make_float3(ray.ori.x, ray.ori.y, ray.ori.z),
             ::make_float3(ray.dir.x, ray.dir.y, ray.dir.z),
             ray.tmin,
             ray.tmax,
             ray.time,
             OptixVisibilityMask(255),
             OPTIX_RAY_FLAG_DISABLE_ANYHIT,
             /*SBToffset:*/0,
             /*SBTstride:*/1,
             /*missSBTIndex:*/0,
             p0,
             p1);
#endif

  return prd.hr;
}

} // namespace visionaray::dco

#endif // WITH_OWL
