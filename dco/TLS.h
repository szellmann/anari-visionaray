// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "visionaray/bvh.h"
// ours
#include "dco/common.h"
#include "dco/Instance.h"
#include "dco/OwlAccel.h"

namespace visionaray::dco {

// TLS //

#ifdef WITH_OWL
typedef OwlTLASRef TLS;
#elif defined(WITH_CUDA)
typedef cuda_bvh<Instance>::bvh_ref TLS;
#elif defined(WITH_HIP)
typedef hip_bvh<Instance>::bvh_ref TLS;
#else
typedef bvh<Instance>::bvh_ref TLS;
#endif

// The accels surface and volume rays traverse: with OWL, the world's
// surface and volume TLASes; otherwise both are the TLS itself
#ifdef WITH_OWL
VSNRAY_FUNC inline const OwlTraversable &surfaceAccel(const TLS &tls)
{ return tls.surfaces; }

VSNRAY_FUNC inline const OwlTraversable &volumeAccel(const TLS &tls)
{ return tls.volumes; }
#else
VSNRAY_FUNC inline const TLS &surfaceAccel(const TLS &tls)
{ return tls; }

VSNRAY_FUNC inline const TLS &volumeAccel(const TLS &tls)
{ return tls; }
#endif

VSNRAY_FUNC
inline hit_record<Ray, primitive<unsigned>> intersectSurfaces(
    Ray ray, const TLS &tls, bool shadow)
{
  ray.intersectionMask
      = Ray::Triangle | Ray::Quad | Ray::Sphere | Ray::Cone | Ray::Cylinder |
        Ray::Curve | Ray::BezierCurve | Ray::ISOSurface;
  if (shadow) {
    ShadowRay shadowRay = *(ShadowRay *)&ray;
    return intersect(shadowRay, surfaceAccel(tls));
  } else {
    return intersect(ray, surfaceAccel(tls));
  }
}

VSNRAY_FUNC
inline HitRecordVolume intersectVolumeBounds(Ray ray, const TLS &tls)
{
  HitRecordVolume result;

  VolumePRD prd;
  prd.hr = &result;
  ray.prd = &prd;

  ray.intersectionMask = Ray::VolumeBounds;

  auto hr = intersect(ray, volumeAccel(tls));

  result.primID = hr.prim_id;
  result.instID = hr.inst_id;
  result.localID = hr.geom_id;

  return result;
}

VSNRAY_FUNC
inline HitRecordVolume intersectVolumes(Ray ray, const TLS &tls)
{
  HitRecordVolume result;

  VolumePRD prd;
  prd.hr = &result;
  prd.rnd = (Random *)ray.prd;
  ray.prd = &prd;

  ray.intersectionMask = Ray::Volume | Ray::GaussianFull;
  auto hr = intersect(ray, volumeAccel(tls));

  result.primID = hr.prim_id;
  result.instID = hr.inst_id;
  result.isect_pos = hr.isect_pos;

  return result;
}

} // namespace visionaray::dco
