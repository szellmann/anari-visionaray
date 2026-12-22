// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// ours
#include "dco/common.h"
#include "dco/Surface.h"
#include "dco/Volume.h"
#include "dco/OwlAccel.h"

namespace visionaray::dco {

// BLS primitives //

struct BLS
{
  enum Type {
    Triangle,
    Quad,
    Sphere,
    Cone,
    Cylinder,
    Curve,
    BezierCurve,
    ISOSurface,
    Volume,
    Unknown,
  };
  Type type{Unknown};
  unsigned blsID{UINT_MAX};
  // ID local to the group the BLS is in
  unsigned localID;
#ifdef WITH_OWL
  // the geometry's data, for the OWLGeom of the BLS (see dco/OwlAccel.h)
  OwlGeomRef asOwl;
#elif defined(WITH_CUDA)
  union {
    cuda_cwbvh<basic_triangle<3,float>>::bvh_ref asTriangle;
    cuda_cwbvh<basic_triangle<3,float>>::bvh_ref asQuad;
    cuda_cwbvh<basic_sphere<float>>::bvh_ref asSphere;
    cuda_cwbvh<dco::Cone>::bvh_ref asCone;
    cuda_cwbvh<basic_cylinder<float>>::bvh_ref asCylinder;
    cuda_cwbvh<dco::BezierCurve>::bvh_ref asBezierCurve;
    cuda_cwbvh<dco::ISOSurface>::bvh_ref asISOSurface;
    cuda_cwbvh<dco::Volume>::bvh_ref asVolume;
  };
#elif defined(WITH_HIP)
  union {
    hip_cwbvh<basic_triangle<3,float>>::bvh_ref asTriangle;
    hip_cwbvh<basic_triangle<3,float>>::bvh_ref asQuad;
    hip_cwbvh<basic_sphere<float>>::bvh_ref asSphere;
    hip_cwbvh<dco::Cone>::bvh_ref asCone;
    hip_cwbvh<basic_cylinder<float>>::bvh_ref asCylinder;
    hip_cwbvh<dco::BezierCurve>::bvh_ref asBezierCurve;
    hip_cwbvh<dco::ISOSurface>::bvh_ref asISOSurface;
    hip_cwbvh<dco::Volume>::bvh_ref asVolume;
  };
#elif defined(WITH_AVX2)
  union {
    bvh8<basic_triangle<3,float>>::bvh_ref asTriangle;
    bvh8<basic_triangle<3,float>>::bvh_ref asQuad;
    // TODO: port/test the other geometry types, too:
    bvh4<basic_sphere<float>>::bvh_ref asSphere;
    bvh4<dco::Cone>::bvh_ref asCone;
    bvh4<basic_cylinder<float>>::bvh_ref asCylinder;
    bvh4<dco::BezierCurve>::bvh_ref asBezierCurve;
    bvh4<dco::ISOSurface>::bvh_ref asISOSurface;
    bvh4<dco::Volume>::bvh_ref asVolume;
  };
#else
  union {
    bvh4<basic_triangle<3,float>>::bvh_ref asTriangle;
    bvh4<basic_triangle<3,float>>::bvh_ref asQuad;
    bvh4<basic_sphere<float>>::bvh_ref asSphere;
    bvh4<dco::Cone>::bvh_ref asCone;
    bvh4<basic_cylinder<float>>::bvh_ref asCylinder;
    bvh4<dco::BezierCurve>::bvh_ref asBezierCurve;
    bvh4<dco::ISOSurface>::bvh_ref asISOSurface;
    bvh4<dco::Volume>::bvh_ref asVolume;
  };
#endif
};

VSNRAY_FUNC
inline aabb get_bounds(const BLS &bls)
{
#if defined(WITH_OWL)
  if (bls.asOwl.numPrims)
    return bls.asOwl.bounds;
#elif defined(WITH_HIP) && !defined(__HIP_DEVICE_COMPILE__)
  // with HIP we currently assume that TLSs are built on the host, so the
  // device-resident root node is staged back via hipMemcpy on the host pass;
  // the device pass falls through to the direct node access below.
  const void *root = nullptr;
  if (bls.type == BLS::Triangle && bls.asTriangle.num_nodes())
    root = bls.asTriangle.nodes();
  if (bls.type == BLS::Quad && bls.asQuad.num_nodes())
    root = bls.asQuad.nodes();
  else if (bls.type == BLS::Sphere && bls.asSphere.num_nodes())
    root = bls.asSphere.nodes();
  else if (bls.type == BLS::Cone && bls.asCone.num_nodes())
    root = bls.asCone.nodes();
  else if (bls.type == BLS::Cylinder && bls.asCylinder.num_nodes())
    root = bls.asCylinder.nodes();
  else if (bls.type == BLS::BezierCurve && bls.asBezierCurve.num_nodes())
    root = bls.asBezierCurve.nodes();
  else if (bls.type == BLS::ISOSurface && bls.asISOSurface.num_nodes())
    root = bls.asISOSurface.nodes();
  else if (bls.type == BLS::Volume && bls.asVolume.num_nodes())
    root = bls.asVolume.nodes();
  if (root) {
    cwbvh_node hip_root;
    HIP_SAFE_CALL(hipMemcpy(&hip_root, root, sizeof(hip_root), hipMemcpyDefault));
    return hip_root.get_bounds();
  }
#else
  if (bls.type == BLS::Triangle && bls.asTriangle.num_nodes())
    return bls.asTriangle.node(0).get_bounds();
  if (bls.type == BLS::Quad && bls.asQuad.num_nodes())
    return bls.asQuad.node(0).get_bounds();
  else if (bls.type == BLS::Sphere && bls.asSphere.num_nodes())
    return bls.asSphere.node(0).get_bounds();
  else if (bls.type == BLS::Cone && bls.asCone.num_nodes())
    return bls.asCone.node(0).get_bounds();
  else if (bls.type == BLS::Cylinder && bls.asCylinder.num_nodes())
    return bls.asCylinder.node(0).get_bounds();
  else if (bls.type == BLS::BezierCurve && bls.asBezierCurve.num_nodes())
    return bls.asBezierCurve.node(0).get_bounds();
  else if (bls.type == BLS::ISOSurface && bls.asISOSurface.num_nodes())
    return bls.asISOSurface.node(0).get_bounds();
  else if (bls.type == BLS::Volume && bls.asVolume.num_nodes())
    return bls.asVolume.node(0).get_bounds();
#endif

  aabb inval;
  inval.invalidate();
  return inval;
}

inline void split_primitive(aabb &L, aabb &R, float plane, int axis, const BLS &bls)
{
  assert(0);
}

#ifndef WITH_OWL
// (with OWL, BLSs are OWLGeoms, traversed by OptiX)
template <detail::traversal_type TT>
VSNRAY_FUNC
inline hit_record<Ray, primitive<unsigned>> intersectBLS(const Ray &ray, const BLS &bls)
{
  hit_record<Ray, primitive<unsigned>> hr;
#if defined(WITH_CUDA) || defined(WITH_HIP)
  default_intersector isect;
  if (bls.type == BLS::Triangle && (ray.intersectionMask & Ray::Triangle))
    hr = intersect_ray1_cwbvh<TT>(ray,bls.asTriangle,isect);
  else if (bls.type == BLS::Quad && (ray.intersectionMask & Ray::Quad))
    hr = intersect_ray1_cwbvh<TT>(ray,bls.asQuad,isect);
  else if (bls.type == BLS::Sphere && (ray.intersectionMask & Ray::Sphere))
    hr = intersect_ray1_cwbvh<TT>(ray,bls.asSphere,isect);
  else if (bls.type == BLS::Cone && (ray.intersectionMask & Ray::Cone))
    hr = intersect_ray1_cwbvh<TT>(ray,bls.asCone,isect);
  else if (bls.type == BLS::Cylinder && (ray.intersectionMask & Ray::Cylinder))
    hr = intersect_ray1_cwbvh<TT>(ray,bls.asCylinder,isect);
  else if (bls.type == BLS::BezierCurve && (ray.intersectionMask & Ray::BezierCurve))
    hr = intersect_ray1_cwbvh<TT>(ray,bls.asBezierCurve,isect);
  else if (bls.type == BLS::ISOSurface && (ray.intersectionMask & Ray::ISOSurface))
    hr = intersect_ray1_cwbvh<TT>(ray,bls.asISOSurface,isect);
  else if (bls.type == BLS::Volume && (ray.intersectionMask & Ray::Volume))
    hr = intersect_ray1_cwbvh<TT>(ray,bls.asVolume,isect);
  else if (bls.type == BLS::Volume && (ray.intersectionMask & Ray::VolumeBounds))
    hr = intersect_ray1_cwbvh<TT>(ray,bls.asVolume,isect);
#else
  default_intersector isect;
  if (bls.type == BLS::Triangle && (ray.intersectionMask & Ray::Triangle))
    hr = intersect_ray1_bvhN<TT>(ray,bls.asTriangle,isect);
  else if (bls.type == BLS::Quad && (ray.intersectionMask & Ray::Quad))
    hr = intersect_ray1_bvhN<TT>(ray,bls.asQuad,isect);
  else if (bls.type == BLS::Sphere && (ray.intersectionMask & Ray::Sphere))
    hr = intersect_ray1_bvhN<TT>(ray,bls.asSphere,isect);
  else if (bls.type == BLS::Cone && (ray.intersectionMask & Ray::Cone))
    hr = intersect_ray1_bvhN<TT>(ray,bls.asCone,isect);
  else if (bls.type == BLS::Cylinder && (ray.intersectionMask & Ray::Cylinder))
    hr = intersect_ray1_bvhN<TT>(ray,bls.asCylinder,isect);
  else if (bls.type == BLS::BezierCurve && (ray.intersectionMask & Ray::BezierCurve))
    hr = intersect_ray1_bvhN<TT>(ray,bls.asBezierCurve,isect);
  else if (bls.type == BLS::ISOSurface && (ray.intersectionMask & Ray::ISOSurface))
    hr = intersect_ray1_bvhN<TT>(ray,bls.asISOSurface,isect);
  else if (bls.type == BLS::Volume && (ray.intersectionMask & Ray::Volume))
    hr = intersect_ray1_bvhN<TT>(ray,bls.asVolume,isect);
  else if (bls.type == BLS::Volume && (ray.intersectionMask & Ray::VolumeBounds))
    hr = intersect_ray1_bvhN<TT>(ray,bls.asVolume,isect);
#endif

  if (hr.hit) {
    hr.geom_id = bls.localID;
  }

  return hr;
}

VSNRAY_FUNC
inline hit_record<Ray, primitive<unsigned>> intersect(const Ray &ray, const BLS &bls)
{
  return intersectBLS<detail::ClosestHit>(ray, bls);
}

VSNRAY_FUNC
inline hit_record<Ray, primitive<unsigned>> intersect(
    const ShadowRay &ray, const BLS &bls)
{
  return intersectBLS<detail::AnyHit>(*(Ray *)&ray, bls);
}

// Shadow rays stop at the first hit on the BVHs above the BLSs, too (the
// TLS and the group BVHs); the default traversal searches for the closest
template <typename BVH,
          typename = std::enable_if_t<is_any_bvh<BVH>::value>>
VSNRAY_FUNC
inline hit_record<Ray, primitive<unsigned>> intersect(
    const ShadowRay &ray, const BVH &bvh)
{
  default_intersector isect;
  return visionaray::intersect<detail::AnyHit>(ray, bvh, isect);
}

// BVHs above the BLSs (the TLS and the group BVHs) //

#if defined(WITH_CUDA)
template <typename P>
using TopLevelBVH = cuda_bvh<P>;
#elif defined(WITH_HIP)
template <typename P>
using TopLevelBVH = hip_bvh<P>;
#elif defined(WITH_AVX2)
template <typename P>
using TopLevelBVH = bvh8<P>;
#else
template <typename P>
using TopLevelBVH = bvh4<P>;
#endif

#if !defined(WITH_CUDA) && !defined(WITH_HIP)
struct Instance;

// Intersects the primitives (instances, BLSs) with the ray type the
// traversal started with, so shadow rays stay shadow rays
template <typename RayType>
struct TopLevelBVHIntersector
{
  template <typename P>
  VSNRAY_FUNC hit_record<Ray, primitive<unsigned>> operator()(
      const Ray &ray, const P &prim)
  {
    return intersect(*(const RayType *)&ray, prim);
  }
};

// Closest hit for rays, any hit for shadow rays, as on the BLSs
template <typename RayType, typename P,
          typename = std::enable_if_t<std::is_same<P, Instance>::value
                                   || std::is_same<P, BLS>::value>>
VSNRAY_FUNC
inline hit_record<Ray, primitive<unsigned>> intersect(const RayType &ray,
    const bvh_ref_t<P, bvh_multi_node<TopLevelBVH<P>::Width>> &bvh)
{
  constexpr detail::traversal_type TT
      = std::is_same<RayType, ShadowRay>::value ? detail::AnyHit
                                                : detail::ClosestHit;
  TopLevelBVHIntersector<RayType> isect;
  return intersect_ray1_bvhN<TT>(*(const Ray *)&ray, bvh, isect);
}
#endif
#endif

} // namespace visionaray::dco
