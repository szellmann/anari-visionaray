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

// OWL accels of DeviceBVH<P>::deviceOwlAccel(), by level:
//
// - geometry (P is a primitive):  OwlGeomRef, the data of one OWLGeom
// - group    (P is BLS):          OwlBLASRef, the group's BLASes, one per
//                                 kind of geometry (OptiX BLASes hold
//                                 either triangles or user geometries)
// - world    (P is Instance):     OwlTLASRef, the world's TLASes, one for
//                                 surfaces and one for volumes, so surface
//                                 and volume rays never meet the other's
//                                 geometry
//
// Each BLS becomes one OWLGeom in a BLAS of its group, each instance
// one TLAS entry per BLAS of its group.

namespace visionaray::dco {

// Geometry level //

struct OwlGeomRef
{
  // the primitives, P[numPrims] (device memory)
  const void *prims{nullptr};
  unsigned numPrims{0};
  // triangles: vertices (float3[3*numPrims]) and indices (int3[numPrims])
  OWLBuffer vertices{nullptr};
  OWLBuffer indices{nullptr};
  aabb bounds;
};

// SBT data of the OWLGeoms; geom_id in hit records is the BLS's localID
struct OwlTrianglesGeomData
{
  const basic_triangle<3,float> *prims;
  unsigned localID;
};

template <typename P>
struct OwlUserGeomData
{
  const P *prims;
  unsigned localID;
  unsigned rayMask; // Ray::IntersectionMask bits the geometry is hit by
};

// Group level //

struct OwlBLASRef
{
  enum Kind { Triangles, Surfaces, Volumes, NumKinds, };
  // per kind, nullptr if the group has no such geometry
  OWLGroup blas[NumKinds]{};
  unsigned numBLSs{0};
  aabb bounds;

  VSNRAY_FUNC unsigned num_primitives() const
  { return numBLSs; }
};

// World level //

// Trivial, so that unions can hold it (dco::Volume); value-initialized
// ({}), it is invalid
struct OwlTraversable
{
  OptixTraversableHandle handle;
  bool valid; // (handles aren't integers everywhere)
};

struct OwlTLASRef
{
  OwlTraversable surfaces{};
  OwlTraversable volumes{};
  unsigned numInstances{0};

  VSNRAY_FUNC unsigned num_primitives() const
  { return numInstances; }
};

// Tracing //

// Per-ray data: the ray (incl. its intersection mask and prd) and the
// closest hit found so far. PRDs of other ray kinds begin with one, so
// that programs can read the ray of any PRD
struct OwlAccelPRD
{
  Ray ray;
  hit_record<Ray, primitive<unsigned>> hr;
};

// Traces prd.ray through accel; PRD begins with an OwlAccelPRD. Only device
// programs trace (VSNRAY_OWL_DEVICE_CODE); host code compiles this, but
// never calls it
template <typename PRD>
VSNRAY_FUNC
inline void owlTrace(const OwlTraversable &accel, PRD &prd, unsigned flags)
{
#ifdef VSNRAY_OWL_DEVICE_CODE
  if (!accel.valid)
    return;

  const Ray &ray = ((OwlAccelPRD &)prd).ray;
  uint32_t p0, p1;
  owl::packPointer(&prd, p0, p1);
  optixTrace(accel.handle,
             ::make_float3(ray.ori.x, ray.ori.y, ray.ori.z),
             ::make_float3(ray.dir.x, ray.dir.y, ray.dir.z),
             ray.tmin,
             ray.tmax,
             ray.time,
             OptixVisibilityMask(255),
             flags,
             /*SBToffset:*/0,
             /*SBTstride:*/1,
             /*missSBTIndex:*/0,
             p0,
             p1);
#endif
}

// Closest hit for rays, any hit for shadow rays, as with Visionaray BVHs
template <typename RayType>
VSNRAY_FUNC
inline hit_record<Ray, primitive<unsigned>> intersect(
    const RayType &ray, const OwlTraversable &accel)
{
  OwlAccelPRD prd;
  prd.ray = ray;
  prd.hr.hit = false;
  prd.hr.t = FLT_MAX;

#ifdef VSNRAY_OWL_DEVICE_CODE
  unsigned flags = OPTIX_RAY_FLAG_DISABLE_ANYHIT;
  if (std::is_same<RayType, ShadowRay>::value)
    flags |= OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT;
  owlTrace(accel, prd, flags);
#endif

  return prd.hr;
}

} // namespace visionaray::dco

#endif // WITH_OWL
