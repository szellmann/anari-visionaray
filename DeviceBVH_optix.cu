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
#include "dco/BLS.h"
#include "dco/OwlAccel.h"

// OWL device programs of the OWLGeoms of BLSs (see DeviceBVH<P>::buildOwl()),
// embedded as DeviceBVH_optix_ptx. Triangles are OptiX triangles with a
// closest hit program; other primitives P are user geometries with
// programs <name>Bounds and <name>Intersect (see owlUserGeomType())

namespace visionaray::dco {

// The ray in object space (that of the instance's group); intersect
// programs only
__device__ inline Ray objectRay(const Ray &worldRay)
{
  const auto ori = optixGetObjectRayOrigin();
  const auto dir = optixGetObjectRayDirection();
  Ray ray = worldRay;
  ray.ori = vec3(ori.x, ori.y, ori.z);
  ray.dir = vec3(dir.x, dir.y, dir.z);
  ray.tmin = optixGetRayTmin();
  ray.tmax = optixGetRayTmax(); // the closest hit so far
  return ray;
}

// The same in closest hit programs, where OptiX has no object space ray
__device__ inline Ray objectRayClosestHit(const Ray &worldRay)
{
  const auto ori = optixTransformPointFromWorldToObjectSpace(optixGetWorldRayOrigin());
  const auto dir = optixTransformVectorFromWorldToObjectSpace(optixGetWorldRayDirection());
  Ray ray = worldRay;
  ray.ori = vec3(ori.x, ori.y, ori.z);
  ray.dir = vec3(dir.x, dir.y, dir.z);
  ray.tmin = optixGetRayTmin();
  ray.tmax = optixGetRayTmax(); // the closest hit so far
  return ray;
}

template <typename P>
__device__ inline void userGeomBounds(
    const void *geomData, owl::box3f &result, int primID)
{
  const auto &gd = *(const OwlUserGeomData<P> *)geomData;
  aabb bounds = get_bounds(gd.prims[primID]);
  result = owl::box3f(owl::vec3f(bounds.min.x, bounds.min.y, bounds.min.z),
                      owl::vec3f(bounds.max.x, bounds.max.y, bounds.max.z));
}

template <typename P>
__device__ inline void userGeomIntersect()
{
  const auto &gd = owl::getProgramData<OwlUserGeomData<P>>();
  OwlAccelPRD &prd = owl::getPRD<OwlAccelPRD>();

  if (!(prd.ray.intersectionMask & gd.rayMask))
    return;

  const Ray ray = objectRay(prd.ray);
  auto hr = intersect(ray, gd.prims[optixGetPrimitiveIndex()]);

  // Without any hit programs, OptiX accepts exactly the hits within
  // [tmin, tmax]. Store the hit before reporting it: with
  // OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT, an accepted report doesn't return
  if (hr.hit && hr.t >= ray.tmin && hr.t <= ray.tmax) {
    hr.geom_id = gd.localID;
    hr.inst_id = optixGetInstanceId();
    hr.isect_pos = ray.ori + hr.t * ray.dir;
    prd.hr = hr;
    optixReportIntersection(hr.t, 0);
  }
}

} // namespace visionaray::dco

// Triangles //

OPTIX_CLOSEST_HIT_PROGRAM(TrianglesClosestHit)()
{
  using namespace visionaray;
  using namespace visionaray::dco;

  const auto &gd = owl::getProgramData<OwlTrianglesGeomData>();
  OwlAccelPRD &prd = owl::getPRD<OwlAccelPRD>();

  const Ray ray = objectRayClosestHit(prd.ray);
  const auto uv = optixGetTriangleBarycentrics();

  hit_record<Ray, primitive<unsigned>> hr;
  hr.hit = true;
  hr.t = ray.tmax;
  hr.u = uv.x;
  hr.v = uv.y;
  hr.prim_id = gd.prims[optixGetPrimitiveIndex()].prim_id;
  hr.geom_id = gd.localID;
  hr.inst_id = optixGetInstanceId();
  hr.isect_pos = ray.ori + hr.t * ray.dir;
  prd.hr = hr;
}

// User geometries //

#define VSNRAY_OWL_USER_GEOM_PROGRAMS(name, P)                              \
  OPTIX_BOUNDS_PROGRAM(name##Bounds)(                                       \
      const void *geomData, owl::box3f &result, int primID)                 \
  {                                                                         \
    visionaray::dco::userGeomBounds<P>(geomData, result, primID);           \
  }                                                                         \
                                                                            \
  OPTIX_INTERSECT_PROGRAM(name##Intersect)()                                \
  {                                                                         \
    visionaray::dco::userGeomIntersect<P>();                                \
  }

VSNRAY_OWL_USER_GEOM_PROGRAMS(Sphere, visionaray::dco::Sphere)
VSNRAY_OWL_USER_GEOM_PROGRAMS(Cone, visionaray::dco::Cone)
VSNRAY_OWL_USER_GEOM_PROGRAMS(Cylinder, visionaray::dco::Cylinder)
VSNRAY_OWL_USER_GEOM_PROGRAMS(BezierCurve, visionaray::dco::BezierCurve)
VSNRAY_OWL_USER_GEOM_PROGRAMS(ISOSurface, visionaray::dco::ISOSurface)
VSNRAY_OWL_USER_GEOM_PROGRAMS(Volume, visionaray::dco::Volume)

// Gaussian splats: closest hit, or gather the closest splats for rays with
// Ray::GaussianResponse (see dco::intersectSplats()) //

OPTIX_BOUNDS_PROGRAM(GaussianBounds)(
    const void *geomData, owl::box3f &result, int primID)
{
  visionaray::dco::userGeomBounds<visionaray::dco::Gaussian>(geomData, result, primID);
}

OPTIX_INTERSECT_PROGRAM(GaussianIntersect)()
{
  using namespace visionaray;
  using namespace visionaray::dco;

  OwlSplatPRD &prd = owl::getPRD<OwlSplatPRD>();
  if (!(prd.base.ray.intersectionMask & Ray::GaussianResponse)) {
    userGeomIntersect<Gaussian>();
    return;
  }

  const auto &gd = owl::getProgramData<OwlUserGeomData<Gaussian>>();
  const Ray ray = objectRay(prd.base.ray);
  auto hr = prd.isect(ray, gd.prims[optixGetPrimitiveIndex()]);

  // full: splats behind the farthest one gathered are culled
  if (hr.hit && hr.t < ray.tmax)
    optixReportIntersection(hr.t, 0);
}

// Rays that miss leave the PRD's hit record as it is
OPTIX_MISS_PROGRAM(OwlAccelMiss)()
{
}
