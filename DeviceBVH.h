// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// std
#include <cstdlib>
#ifdef WITH_OWL
#include <cstddef>
#include <type_traits>
#include <vector>
#endif
// visionaray
#include "visionaray/bvh.h"
#if defined(WITH_CUDA)
#include "visionaray/cuda/safe_call.h"
#if defined(__CUDACC__)
#include "visionaray/detail/bvh/cuda_lbvh.h"
#endif
#elif defined(WITH_HIP)
#include "visionaray/hip/safe_call.h"
#if defined(__HIPCC__)
#include "visionaray/detail/bvh/hip_lbvh.h"
#endif
#endif
// ours
#include "TimeStamp.h"
#include "VisionarayGlobalState.h"
#ifdef WITH_OWL
#include "dco/BLS.h"
#include "dco/Instance.h"
#include "dco/OwlAccel.h"
#include "DeviceArray.h"
#include "OwlContext.h"
// the OWL accels' device programs (see DeviceBVH_optix.cu)
extern "C" char DeviceBVH_optix_ptx[];
#endif

#define BVH_FLAG_ENABLE_SPATIAL_SPLITS 1
#define BVH_FLAG_PREFER_FAST_BUILD     2
#define BVH_FLAG_NO_STREAM_SYNCHRONIZE 4

namespace visionaray {

#ifdef WITH_OWL
// OWL accel refs of DeviceBVH<P>, by level (see dco/OwlAccel.h)
template <typename P>
struct OwlAccelRefType { typedef dco::OwlGeomRef type; };

template <>
struct OwlAccelRefType<dco::BLS> { typedef dco::OwlBLASRef type; };

template <>
struct OwlAccelRefType<dco::Instance> { typedef dco::OwlTLASRef type; };

// The module with the programs of all OWL accels; created once, like
// the context
inline OWLModule owlAccelModule()
{
  static OWLModule module = []() {
    OWLContext context = owlDeviceContext();
    OWLModule m = owlModuleCreate(context, DeviceBVH_optix_ptx);
    OWLMissProg miss = owlMissProgCreate(context, m, "OwlAccelMiss", 0, nullptr, 0);
    owlMissProgSet(context, 0, miss);
    owlProgramsChanged();
    return m;
  }();
  return module;
}

// Geometry types of the OWLGeoms of BLSs (programs in DeviceBVH_optix.cu);
// created once each
inline OWLGeomType owlTrianglesGeomType()
{
  static OWLGeomType type = []() {
    typedef dco::OwlTrianglesGeomData GD;
    OWLVarDecl vars[] = {
      { "prims", OWL_RAW_POINTER, (uint32_t)offsetof(GD, prims) },
      { "localID", OWL_UINT, (uint32_t)offsetof(GD, localID) },
      { nullptr }
    };
    OWLGeomType t = owlGeomTypeCreate(
        owlDeviceContext(), OWL_GEOM_TRIANGLES, sizeof(GD), vars, -1);
    owlGeomTypeSetClosestHit(t, 0, owlAccelModule(), "TrianglesClosestHit");
    owlProgramsChanged();
    return t;
  }();
  return type;
}

// program names must stay valid (string literals)
template <typename P>
inline OWLGeomType owlUserGeomType(const char *bounds, const char *intersect)
{
  static OWLGeomType type = [bounds, intersect]() {
    typedef dco::OwlUserGeomData<P> GD;
    OWLVarDecl vars[] = {
      { "prims", OWL_RAW_POINTER, (uint32_t)offsetof(GD, prims) },
      { "localID", OWL_UINT, (uint32_t)offsetof(GD, localID) },
      { "rayMask", OWL_UINT, (uint32_t)offsetof(GD, rayMask) },
      { nullptr }
    };
    OWLGeomType t = owlGeomTypeCreate(
        owlDeviceContext(), OWL_GEOM_USER, sizeof(GD), vars, -1);
    owlGeomTypeSetBoundsProg(t, owlAccelModule(), bounds);
    owlGeomTypeSetIntersectProg(t, 0, owlAccelModule(), intersect);
    owlProgramsChanged();
    return t;
  }();
  return type;
}

// User geometry type and intersection mask bits of a BLS type
inline OWLGeomType owlUserGeomType(dco::BLS::Type type, unsigned &rayMask)
{
  switch (type) {
  case dco::BLS::Sphere:
    rayMask = Ray::Sphere;
    return owlUserGeomType<dco::Sphere>("SphereBounds", "SphereIntersect");
  case dco::BLS::Cone:
    rayMask = Ray::Cone;
    return owlUserGeomType<dco::Cone>("ConeBounds", "ConeIntersect");
  case dco::BLS::Cylinder:
    rayMask = Ray::Cylinder;
    return owlUserGeomType<dco::Cylinder>("CylinderBounds", "CylinderIntersect");
  case dco::BLS::BezierCurve:
    rayMask = Ray::BezierCurve;
    return owlUserGeomType<dco::BezierCurve>("BezierCurveBounds", "BezierCurveIntersect");
  case dco::BLS::ISOSurface:
    rayMask = Ray::ISOSurface;
    return owlUserGeomType<dco::ISOSurface>("ISOSurfaceBounds", "ISOSurfaceIntersect");
  case dco::BLS::Volume:
    rayMask = Ray::Volume | Ray::VolumeBounds;
    return owlUserGeomType<dco::Volume>("VolumeBounds", "VolumeIntersect");
  default:
    rayMask = 0;
    return nullptr;
  }
}

// User geometry type and intersection mask bits of primitives that device
// programs trace directly (see DeviceBVH<P>::deviceOwlTraversable())
template <typename P>
inline OWLGeomType owlTraversableGeomType(unsigned &rayMask);

template <>
inline OWLGeomType owlTraversableGeomType<dco::Gaussian>(unsigned &rayMask)
{
  rayMask = Ray::GaussianFull | Ray::GaussianResponse;
  return owlUserGeomType<dco::Gaussian>("GaussianBounds", "GaussianIntersect");
}

inline void owlReleaseGeom(OWLGeom geom)
{
  if (geom)
    owlGeomRelease(geom);
}

inline void owlReleaseGroup(OWLGroup group)
{
  if (group)
    owlGroupRelease(group);
}
#endif

#ifdef WITH_OWL
namespace detail {

// so that bvh_t can use DeviceArray
template <typename T>
struct vector_traits<DeviceArray<T>>
{
  template <typename U>
  using rebind = DeviceArray<U>;
};

} // namespace detail
#endif

template<typename P>
struct DeviceBVH
{
 public:
#if defined(WITH_CUDA)
  typedef cuda_bvh<P> DeviceBVH2;
  typedef bvh4<P> DeviceBVH4;
  typedef bvh8<P> DeviceBVH8;
  typedef cuda_cwbvh<P> DeviceCWBVH;
#elif defined(WITH_HIP)
  typedef hip_bvh<P> DeviceBVH2;
  typedef bvh4<P> DeviceBVH4;
  typedef bvh8<P> DeviceBVH8;
  typedef hip_cwbvh<P> DeviceCWBVH;
#else
#ifdef WITH_OWL
  typedef bvh_t<DeviceArray<P>, DeviceArray<bvh_node>> DeviceBVH2;
#else
  typedef bvh<P> DeviceBVH2;
#endif
  typedef bvh4<P> DeviceBVH4;
  typedef bvh8<P> DeviceBVH8;
  typedef cwbvh<P> DeviceCWBVH;
#endif

  DeviceBVH(VisionarayGlobalState *s);
#ifdef WITH_OWL
  // owns OWL objects
  ~DeviceBVH();
  DeviceBVH(const DeviceBVH &) = delete;
  DeviceBVH &operator=(const DeviceBVH &) = delete;
#endif

  void update(const P *prims, unsigned numPrims, unsigned flags);

  //=======================================================
  // get device refs, *rebuild BVHs* if outdated
  //=======================================================
  typename DeviceBVH2::bvh_ref  deviceBVH2();
  typename DeviceBVH4::bvh_ref  deviceBVH4();
  typename DeviceBVH8::bvh_ref  deviceBVH8();
  typename DeviceCWBVH::bvh_ref deviceCWBVH();
#ifdef WITH_OWL
  // OWL accel: geometry data, BLASes or TLASes, depending on the
  // level of P (see dco/OwlAccel.h)
  typedef typename OwlAccelRefType<P>::type DeviceOwlAccelRef;
  DeviceOwlAccelRef deviceOwlAccel();
  // geometry level: the primitives as one OWLGeom in a BLAS of its own,
  // for device programs that trace them directly
  dco::OwlTraversable deviceOwlTraversable();
#endif

  //=======================================================
  // get BVH bounds, *no BVH rebuilds*
  //=======================================================
  aabb getBounds();

  TimeStamp lastUpdateTime() const;
  TimeStamp lastRebuildTime() const;

 private:
  void rebuildHostBVH2(int max_allowed_leaf_size = -1);
  void rebuildHostBVH4();
  void rebuildHostBVH8();
  void rebuildHostCWBVH();

  void rebuildDeviceBVH2();
  void rebuildDeviceBVH4();
  void rebuildDeviceBVH8();
  void rebuildDeviceCWBVH();
#ifdef WITH_OWL
  void rebuildDeviceOwlAccel();
  void buildOwl(dco::OwlGeomRef &ref, const P *hostPrimitives);
  void buildOwl(dco::OwlBLASRef &ref, const P *hostPrimitives);
  void buildOwl(dco::OwlTLASRef &ref, const P *hostPrimitives);
  void releaseOwl();
#endif

  template<typename DST_T, typename SRC_T>
  inline void copyBVH(DST_T &dst, const SRC_T &src);

  VisionarayGlobalState *deviceState();

  bvh<P>          m_hostBVH2;
  bvh4<P>         m_hostBVH4;
  bvh8<P>         m_hostBVH8;
  cwbvh<P>        m_hostCWBVH;

  DeviceBVH2      m_deviceBVH2;
  DeviceBVH4      m_deviceBVH4;
  DeviceBVH8      m_deviceBVH8;
  DeviceCWBVH     m_deviceCWBVH;

#ifdef WITH_OWL
  DeviceOwlAccelRef     m_owlAccel;
  dco::OwlTraversable   m_owlTraversable{};
  aabb                  m_owlBounds;
  // group level: the BLSs' geoms; group and world level: BLASes/TLASes
  std::vector<OWLGeom>  m_owlGeoms;
  std::vector<OWLGroup> m_owlGroups;
  // geometry level, triangles: vertices and indices
  DeviceArray<vec3f>    m_owlVertices;
  DeviceArray<vec3i>    m_owlIndices;
#endif

  const P        *m_primitives{nullptr};
  unsigned        m_numPrimitives{0};
  unsigned        m_flags{0};

  VisionarayGlobalState *m_state{nullptr};

  TimeStamp m_lastUpdate{0};
  struct {
    TimeStamp BVH2{0};
    TimeStamp BVH4{0};
    TimeStamp BVH8{0};
    TimeStamp CWBVH{0};
    TimeStamp OWL{0}; // (device only)
  } m_hostRebuild, m_deviceRebuild;
};


// ========================================================
// Impl
// ========================================================

template<typename P>
DeviceBVH<P>::DeviceBVH(VisionarayGlobalState *s) : m_state(s)
{
#ifdef WITH_OWL
  m_owlBounds.invalidate();
#endif
}

#ifdef WITH_OWL
template<typename P>
DeviceBVH<P>::~DeviceBVH()
{
  releaseOwl();
}
#endif

template<typename P>
void DeviceBVH<P>::update(const P *prims, unsigned numPrims, unsigned flags)
{
  m_primitives = prims;
  m_numPrimitives = numPrims;
  m_flags = flags;

  m_lastUpdate = newTimeStamp();
}

template<typename P>
typename DeviceBVH<P>::DeviceBVH2::bvh_ref DeviceBVH<P>::deviceBVH2() {
  rebuildDeviceBVH2();
  return m_deviceBVH2.ref();
}

template<typename P>
typename DeviceBVH<P>::DeviceBVH4::bvh_ref DeviceBVH<P>::deviceBVH4() {
  rebuildDeviceBVH4();
  return m_deviceBVH4.ref();
}

template<typename P>
typename DeviceBVH<P>::DeviceBVH8::bvh_ref DeviceBVH<P>::deviceBVH8() {
  rebuildDeviceBVH8();
  return m_deviceBVH8.ref();
}

template<typename P>
typename DeviceBVH<P>::DeviceCWBVH::bvh_ref DeviceBVH<P>::deviceCWBVH() {
  rebuildDeviceCWBVH();
  return m_deviceCWBVH.ref();
}

#ifdef WITH_OWL
template<typename P>
typename DeviceBVH<P>::DeviceOwlAccelRef DeviceBVH<P>::deviceOwlAccel() {
  rebuildDeviceOwlAccel();
  return m_owlAccel;
}
#endif

template<typename P>
aabb DeviceBVH<P>::getBounds() {
#ifdef WITH_OWL
  // OWL accels don't provide their bounds: computed when they're built
  if (m_deviceRebuild.OWL != 0 && m_deviceRebuild.OWL == lastRebuildTime()) {
    return m_owlBounds;
  }
#endif

  if (m_hostBVH2.num_nodes()) {
    return m_hostBVH2.node(0).get_bounds();
  } else if (m_hostBVH4.num_nodes()) {
    return m_hostBVH4.node(0).get_bounds();
  } else if (m_hostBVH8.num_nodes()) {
    return m_hostBVH8.node(0).get_bounds();
  } else if (m_hostCWBVH.num_nodes()) {
    return m_hostCWBVH.node(0).get_bounds();
  }

  if (m_deviceBVH2.num_nodes()) {
    bvh_node n;
#if defined(WITH_CUDA)
    CUDA_SAFE_CALL(cudaMemcpyAsync(&n,m_deviceBVH2.nodes().data(),sizeof(n),
                                   cudaMemcpyDeviceToHost,
                                   deviceState()->syncContext->copyStream));
    CUDA_SAFE_CALL(cudaStreamSynchronize(deviceState()->syncContext->copyStream));
#elif defined(WITH_HIP)
    HIP_SAFE_CALL(hipMemcpyAsync(&n,m_deviceBVH2.nodes().data(),sizeof(n),
                                 hipMemcpyDeviceToHost,
                                 deviceState()->syncContext->copyStream));
    HIP_SAFE_CALL(hipStreamSynchronize(deviceState()->syncContext->copyStream));
#else
    memcpy(&n,m_deviceBVH2.nodes().data(),sizeof(n));
#endif
    return n.get_bounds();
  } else if (m_deviceBVH4.num_nodes()) {
    bvh_multi_node<4> n;
#if defined(WITH_CUDA)
    CUDA_SAFE_CALL(cudaMemcpyAsync(&n,m_deviceBVH4.nodes().data(),sizeof(n),
                                   cudaMemcpyDeviceToHost,
                                   deviceState()->syncContext->copyStream));
    CUDA_SAFE_CALL(cudaStreamSynchronize(deviceState()->syncContext->copyStream));
#elif defined(WITH_HIP)
    HIP_SAFE_CALL(hipMemcpyAsync(&n,m_deviceBVH4.nodes().data(),sizeof(n),
                                 hipMemcpyDeviceToHost,
                                 deviceState()->syncContext->copyStream));
    HIP_SAFE_CALL(hipStreamSynchronize(deviceState()->syncContext->copyStream));
#else
    memcpy(&n,m_deviceBVH4.nodes().data(),sizeof(n));
#endif
    return n.get_bounds();
  } else if (m_deviceBVH8.num_nodes()) {
    bvh_multi_node<8> n;
#if defined(WITH_CUDA)
    CUDA_SAFE_CALL(cudaMemcpyAsync(&n,m_deviceBVH8.nodes().data(),sizeof(n),
                                   cudaMemcpyDeviceToHost,
                                   deviceState()->syncContext->copyStream));
    CUDA_SAFE_CALL(cudaStreamSynchronize(deviceState()->syncContext->copyStream));
#elif defined(WITH_HIP)
    HIP_SAFE_CALL(hipMemcpyAsync(&n,m_deviceBVH8.nodes().data(),sizeof(n),
                                 hipMemcpyDeviceToHost,
                                 deviceState()->syncContext->copyStream));
    HIP_SAFE_CALL(hipStreamSynchronize(deviceState()->syncContext->copyStream));
#else
    memcpy(&n,m_deviceBVH8.nodes().data(),sizeof(n));
#endif
    return n.get_bounds();
  } else if (m_deviceCWBVH.num_nodes()) {
    cwbvh_node n;
#if defined(WITH_CUDA)
    CUDA_SAFE_CALL(cudaMemcpyAsync(&n,m_deviceCWBVH.nodes().data(),sizeof(n),
                                   cudaMemcpyDeviceToHost,
                                   deviceState()->syncContext->copyStream));
    CUDA_SAFE_CALL(cudaStreamSynchronize(deviceState()->syncContext->copyStream));
#elif defined(WITH_HIP)
    HIP_SAFE_CALL(hipMemcpyAsync(&n,m_deviceCWBVH.nodes().data(),sizeof(n),
                                 hipMemcpyDeviceToHost,
                                 deviceState()->syncContext->copyStream));
    HIP_SAFE_CALL(hipStreamSynchronize(deviceState()->syncContext->copyStream));
#else
    memcpy(&n,m_deviceCWBVH.nodes().data(),sizeof(n));
#endif
    return n.get_bounds();
  }

  aabb inval;
  inval.invalidate();
  return inval;
}

template<typename P>
TimeStamp DeviceBVH<P>::lastUpdateTime() const {
  return m_lastUpdate;
}

template<typename P>
TimeStamp DeviceBVH<P>::lastRebuildTime() const {
  // this is lazy.. TODO: provide finer granularity
  // only if needed (i.e., the same BVH is built twice,
  // yet with different low-level types, which is rather
  // unlikely as of now..)
  return std::max(m_hostRebuild.BVH2,std::max(
                  m_hostRebuild.BVH4,std::max(
                  m_hostRebuild.BVH8,std::max(
                  m_hostRebuild.CWBVH,std::max(
                  m_deviceRebuild.BVH2,std::max(
                  m_deviceRebuild.BVH4,std::max(
                  m_deviceRebuild.BVH8,std::max(
                  m_deviceRebuild.CWBVH,
                  m_deviceRebuild.OWL))))))));
}

template<typename P>
void DeviceBVH<P>::rebuildHostBVH2(int max_allowed_leaf_size) {
  if (m_hostRebuild.BVH2 >= m_lastUpdate) {
    return;
  }

  P *hPrimitives{nullptr};
#if defined(WITH_CUDA)
  cudaPointerAttributes attributes = {};
  CUDA_SAFE_CALL(cudaPointerGetAttributes(&attributes,m_primitives));
  if (attributes.devicePointer) {
    hPrimitives = (P *)std::malloc(sizeof(P)*m_numPrimitives);
    CUDA_SAFE_CALL(cudaMemcpyAsync(hPrimitives,m_primitives,sizeof(P)*m_numPrimitives,
                                   cudaMemcpyDeviceToHost,
                                   deviceState()->syncContext->copyStream));
  } else {
    hPrimitives = (P *)m_primitives;
  }
#elif defined(WITH_HIP)
  hipPointerAttribute_t attributes = {};
  HIP_SAFE_CALL(hipPointerGetAttributes(&attributes,m_primitives));
  if (attributes.type == hipMemoryTypeDevice) {
    hPrimitives = (P *)std::malloc(sizeof(P)*m_numPrimitives);
    HIP_SAFE_CALL(hipMemcpyAsync(hPrimitives,m_primitives,sizeof(P)*m_numPrimitives,
                                 hipMemcpyDeviceToHost,
                                 deviceState()->syncContext->copyStream));
    // unlike CUDA, HIP does not guarantee that a copy to pageable
    // memory has completed on return, and the builder reads it next
    HIP_SAFE_CALL(hipStreamSynchronize(deviceState()->syncContext->copyStream));
  } else {
    hPrimitives = (P *)m_primitives;
  }
#else
  hPrimitives = (P *)m_primitives;
#endif

  if (m_flags & BVH_FLAG_PREFER_FAST_BUILD) {
    assert(max_allowed_leaf_size == -1);
    lbvh_builder builder;
    m_hostBVH2 = builder.build(bvh<P>{},hPrimitives,m_numPrimitives);
  } else {
    binned_sah_builder builder;
    builder.enable_spatial_splits(m_flags & BVH_FLAG_ENABLE_SPATIAL_SPLITS);
    m_hostBVH2 = builder.build(bvh<P>{},hPrimitives,m_numPrimitives,max_allowed_leaf_size);
  }

#if defined(WITH_CUDA)
  if (attributes.devicePointer) {
    std::free(hPrimitives);
  }
#elif defined(WITH_HIP)
  if (attributes.type == hipMemoryTypeDevice) {
    std::free(hPrimitives);
  }
#endif

  // Only synchronize if app won't do it for us!
  if (!(m_flags & BVH_FLAG_NO_STREAM_SYNCHRONIZE)) {
#if defined(WITH_CUDA)
    CUDA_SAFE_CALL(cudaStreamSynchronize(deviceState()->syncContext->copyStream));
#elif defined(WITH_HIP)
    HIP_SAFE_CALL(hipStreamSynchronize(deviceState()->syncContext->copyStream));
#endif
  }
  m_hostRebuild.BVH2 = newTimeStamp();
}

template<typename P>
void DeviceBVH<P>::rebuildHostBVH4() {
  if (m_hostRebuild.BVH4 >= m_lastUpdate) {
    return;
  }

  rebuildHostBVH2();

  if (m_hostBVH2.num_nodes() && m_hostBVH2.nodes()[0].get_bounds().valid()) {
    bvh_collapser collapser;
    collapser.collapse(m_hostBVH2, m_hostBVH4, deviceState()->syncContext->threadPool);
  } else {
    m_hostBVH4 = {};
  }

  m_hostRebuild.BVH4 = newTimeStamp();
}

template<typename P>
void DeviceBVH<P>::rebuildHostBVH8() {
  if (m_hostRebuild.BVH8 >= m_lastUpdate) {
    return;
  }

  rebuildHostBVH2();

  if (m_hostBVH2.num_nodes() && m_hostBVH2.nodes()[0].get_bounds().valid()) {
    bvh_collapser collapser;
    collapser.collapse(m_hostBVH2, m_hostBVH8, deviceState()->syncContext->threadPool);
  } else {
    m_hostBVH8 = {};
  }

  m_hostRebuild.BVH8 = newTimeStamp();
}

template<typename P>
void DeviceBVH<P>::rebuildHostCWBVH() {
  if (m_hostRebuild.CWBVH >= m_lastUpdate) {
    return;
  }

  rebuildHostBVH2(3);

  if (m_hostBVH2.num_nodes() && m_hostBVH2.nodes()[0].get_bounds().valid()) {
    cwbvh_collapser collapser;
    collapser.collapse(m_hostBVH2, m_hostCWBVH, deviceState()->syncContext->threadPool);
  } else {
    m_hostCWBVH = {};
  }

  m_hostRebuild.CWBVH = newTimeStamp();
}

template<typename P>
void DeviceBVH<P>::rebuildDeviceBVH2() {
  if (m_deviceRebuild.BVH2 >= m_lastUpdate) {
    return;
  }

#if defined(WITH_OWL) && !defined(WITH_CUDA)
  // No GPU builder
  rebuildHostBVH2(m_flags & BVH_FLAG_PREFER_FAST_BUILD ? -1 : 1);
  copyBVH(m_deviceBVH2, m_hostBVH2);
#else
  if (m_flags & BVH_FLAG_PREFER_FAST_BUILD) {
    P *dPrimitives{nullptr};
#if defined(WITH_CUDA)
    cudaPointerAttributes attributes = {};
    CUDA_SAFE_CALL(cudaPointerGetAttributes(&attributes,m_primitives));
    if (attributes.devicePointer) {
      dPrimitives = (P *)m_primitives;
    } else {
      CUDA_SAFE_CALL(cudaHostAlloc(&dPrimitives,sizeof(P)*m_numPrimitives,
                                   cudaHostAllocDefault));
      CUDA_SAFE_CALL(cudaMemcpyAsync(dPrimitives,m_primitives,sizeof(P)*m_numPrimitives,
                                     cudaMemcpyHostToDevice,
                                     deviceState()->syncContext->copyStream));
    }
#elif defined(WITH_HIP)
    hipPointerAttribute_t attributes = {};
    HIP_SAFE_CALL(hipPointerGetAttributes(&attributes,m_primitives));
    if (attributes.type == hipMemoryTypeDevice) {
      dPrimitives = (P *)m_primitives;
    } else {
      HIP_SAFE_CALL(hipMalloc(&dPrimitives,sizeof(P)*m_numPrimitives));
      HIP_SAFE_CALL(hipMemcpyAsync(dPrimitives,m_primitives,sizeof(P)*m_numPrimitives,
                                   hipMemcpyHostToDevice,
                                   deviceState()->syncContext->copyStream));
    }
#else
    dPrimitives = (P *)m_primitives;
#endif
#if defined(__CUDACC__)
    cuda::lbvh_builder builder;
#elif defined(__HIPCC__)
    hip::lbvh_builder builder;
#else
    lbvh_builder builder;
#endif
    m_deviceBVH2 = builder.build(DeviceBVH2{},dPrimitives,m_numPrimitives);
    m_hostBVH2 = {}; // outdated, if there is one
#if defined(WITH_CUDA)
    if (!attributes.devicePointer) {
      CUDA_SAFE_CALL(cudaFreeHost(dPrimitives));
    }
#elif defined(WITH_HIP)
    if (attributes.type != hipMemoryTypeDevice) {
      HIP_SAFE_CALL(hipFree(dPrimitives));
    }
#endif
  } else {
    // Until we have a high-quality GPU builder, do that on the CPU!
    // These are top-level BVHs, where testing a primitive (e.g. an instance)
    // means to traverse another BVH: only put one in each leaf
    rebuildHostBVH2(1);

    copyBVH(m_deviceBVH2, m_hostBVH2);
  }
#endif

  // Only synchronize if app won't do it for us!
  if (!(m_flags & BVH_FLAG_NO_STREAM_SYNCHRONIZE)) {
#if defined(WITH_CUDA)
    CUDA_SAFE_CALL(cudaStreamSynchronize(deviceState()->syncContext->copyStream));
#elif defined(WITH_HIP)
    HIP_SAFE_CALL(hipStreamSynchronize(deviceState()->syncContext->copyStream));
#endif
  }
  m_deviceRebuild.BVH2 = newTimeStamp();
}

template<typename P>
void DeviceBVH<P>::rebuildDeviceBVH4() {
  if (m_deviceRebuild.BVH4 >= m_lastUpdate) {
    return;
  }

  rebuildHostBVH4();

  m_deviceBVH4 = m_hostBVH4;

  m_deviceRebuild.BVH4 = newTimeStamp();
}

template<typename P>
void DeviceBVH<P>::rebuildDeviceBVH8() {
  if (m_deviceRebuild.BVH8 >= m_lastUpdate) {
    return;
  }

  rebuildHostBVH8();

  m_deviceBVH8 = m_hostBVH8;

  m_deviceRebuild.BVH8 = newTimeStamp();
}

template<typename P>
void DeviceBVH<P>::rebuildDeviceCWBVH() {
  if (m_deviceRebuild.CWBVH >= m_lastUpdate) {
    return;
  }

  rebuildHostCWBVH();

  copyBVH(m_deviceCWBVH, m_hostCWBVH);

  m_deviceRebuild.CWBVH = newTimeStamp();
}

#ifdef WITH_OWL
template<typename P>
void DeviceBVH<P>::rebuildDeviceOwlAccel() {
  if (m_deviceRebuild.OWL >= m_lastUpdate) {
    return;
  }

  releaseOwl();
  m_owlAccel = {};
  m_owlTraversable = {};

  const std::vector<P> hostPrimitives = hostCopy(m_primitives,
      m_numPrimitives, deviceState()->syncContext);

  m_owlBounds.invalidate();
  for (const P &prim : hostPrimitives) {
    aabb bounds = get_bounds(prim);
    if (bounds.valid())
      m_owlBounds.insert(bounds);
  }

  if (m_numPrimitives > 0) {
    buildOwl(m_owlAccel, hostPrimitives.data());
  }

  m_deviceRebuild.OWL = newTimeStamp();
}

// Geometry level: the data of the OWLGeoms the groups create for BLSs
template<typename P>
void DeviceBVH<P>::buildOwl(dco::OwlGeomRef &ref, const P *hostPrimitives) {
  ref.prims = m_primitives;
  ref.numPrims = m_numPrimitives;
  ref.bounds = m_owlBounds;

  if constexpr (std::is_same<P, basic_triangle<3,float>>::value) {
    m_owlVertices = DeviceArray<vec3f>(m_numPrimitives * 3);
    m_owlIndices = DeviceArray<vec3i>(m_numPrimitives);
    std::vector<vec3f> vertices(m_owlVertices.size());
    std::vector<vec3i> indices(m_owlIndices.size());
    for (unsigned i = 0; i < m_numPrimitives; ++i) {
      const P &tri = hostPrimitives[i];
      vertices[i * 3] = tri.v1;
      vertices[i * 3 + 1] = tri.v1 + tri.e1;
      vertices[i * 3 + 2] = tri.v1 + tri.e2;
      indices[i] = vec3i(i * 3, i * 3 + 1, i * 3 + 2);
    }
    deviceMemcpy(m_owlVertices.data(), vertices.data(), vertices.size() * sizeof(vec3f),
                 deviceState()->syncContext);
    deviceMemcpy(m_owlIndices.data(), indices.data(), indices.size() * sizeof(vec3i),
                 deviceState()->syncContext);
    ref.vertices = m_owlVertices.owlBuffer();
    ref.indices = m_owlIndices.owlBuffer();
  }
}

// Group level: one OWLGeom per BLS, in one BLAS per kind of geometry
template<typename P>
void DeviceBVH<P>::buildOwl(dco::OwlBLASRef &ref, const P *hostPrimitives) {
  OWLContext context = owlDeviceContext();
  std::vector<OWLGeom> geoms[dco::OwlBLASRef::NumKinds];

  for (unsigned i = 0; i < m_numPrimitives; ++i) {
    const dco::BLS &bls = hostPrimitives[i];
    const dco::OwlGeomRef &data = bls.asOwl;
    if (data.numPrims == 0)
      continue;

    OWLGeom geom{nullptr};
    if (bls.type == dco::BLS::Triangle || bls.type == dco::BLS::Quad) {
      geom = owlGeomCreate(context, owlTrianglesGeomType());
      owlTrianglesSetVertices(geom, data.vertices, data.numPrims * 3, sizeof(vec3f), 0);
      owlTrianglesSetIndices(geom, data.indices, data.numPrims, sizeof(vec3i), 0);
      geoms[dco::OwlBLASRef::Triangles].push_back(geom);
    } else {
      unsigned rayMask = 0;
      OWLGeomType type = owlUserGeomType(bls.type, rayMask);
      if (!type)
        continue;
      geom = owlGeomCreate(context, type);
      owlGeomSetPrimCount(geom, data.numPrims);
      owlGeomSet1ui(geom, "rayMask", rayMask);
      geoms[bls.type == dco::BLS::Volume ? dco::OwlBLASRef::Volumes
                                         : dco::OwlBLASRef::Surfaces].push_back(geom);
    }
    owlGeomSetPointer(geom, "prims", data.prims);
    owlGeomSet1ui(geom, "localID", bls.localID);
    m_owlGeoms.push_back(geom);
  }

  // bounds programs run when user geometry BLASes are built
  owlBuildProgramsIfChanged();

  for (int kind = 0; kind < dco::OwlBLASRef::NumKinds; ++kind) {
    if (geoms[kind].empty())
      continue;
    OWLGroup blas = kind == dco::OwlBLASRef::Triangles
        ? owlTrianglesGeomGroupCreate(context, geoms[kind].size(), geoms[kind].data())
        : owlUserGeomGroupCreate(context, geoms[kind].size(), geoms[kind].data());
    owlGroupBuildAccel(blas);
    ref.blas[kind] = blas;
    m_owlGroups.push_back(blas);
  }
  owlSBTChanged();

  ref.numBLSs = m_numPrimitives;
  ref.bounds = m_owlBounds;
}

// World level: a surface and a volume TLAS, with one entry per instance
// and BLAS of its group (motion transforms: first transform only)
template<typename P>
void DeviceBVH<P>::buildOwl(dco::OwlTLASRef &ref, const P *hostPrimitives) {
  enum { SurfaceTLAS, VolumeTLAS, NumTLASs };
  std::vector<OWLGroup> blases[NumTLASs];
  std::vector<uint32_t> instIDs[NumTLASs];
  std::vector<float> transforms[NumTLASs];

  auto addEntry = [&](int tlas, OWLGroup blas, const dco::Instance &inst) {
    if (!blas)
      return;
    // 4x3, column-major
    const mat4 &m = inst.hostXfms[0];
    blases[tlas].push_back(blas);
    instIDs[tlas].push_back(inst.instID);
    for (int col = 0; col < 4; ++col) {
      transforms[tlas].push_back(m(col).x);
      transforms[tlas].push_back(m(col).y);
      transforms[tlas].push_back(m(col).z);
    }
  };

  for (unsigned i = 0; i < m_numPrimitives; ++i) {
    const dco::Instance &inst = hostPrimitives[i];
    if (!inst.xfms || inst.len == 0)
      continue;
    addEntry(SurfaceTLAS, inst.theBVH.blas[dco::OwlBLASRef::Triangles], inst);
    addEntry(SurfaceTLAS, inst.theBVH.blas[dco::OwlBLASRef::Surfaces], inst);
    addEntry(VolumeTLAS, inst.theBVH.blas[dco::OwlBLASRef::Volumes], inst);
  }

  dco::OwlTraversable *traversables[NumTLASs] = { &ref.surfaces, &ref.volumes };
  for (int t = 0; t < NumTLASs; ++t) {
    if (blases[t].empty())
      continue;
    OWLGroup tlas = owlInstanceGroupCreate(owlDeviceContext(),
                                           blases[t].size(),
                                           blases[t].data(),
                                           instIDs[t].data(),
                                           transforms[t].data(),
                                           OWL_MATRIX_FORMAT_OWL);
    owlGroupBuildAccel(tlas);
    traversables[t]->handle = owlGroupGetTraversable(tlas, 0);
    traversables[t]->valid = true;
    m_owlGroups.push_back(tlas);
  }
  owlSBTChanged();

  ref.numInstances = m_numPrimitives;
}

template<typename P>
dco::OwlTraversable DeviceBVH<P>::deviceOwlTraversable() {
  rebuildDeviceOwlAccel();
  if (m_owlTraversable.valid || m_numPrimitives == 0)
    return m_owlTraversable;

  OWLContext context = owlDeviceContext();
  unsigned rayMask = 0;
  OWLGeom geom = owlGeomCreate(context, owlTraversableGeomType<P>(rayMask));
  owlGeomSetPrimCount(geom, m_numPrimitives);
  owlGeomSetPointer(geom, "prims", m_primitives);
  owlGeomSet1ui(geom, "localID", 0);
  owlGeomSet1ui(geom, "rayMask", rayMask);
  m_owlGeoms.push_back(geom);

  // bounds programs run when user geometry BLASes are built
  owlBuildProgramsIfChanged();

  OWLGroup blas = owlUserGeomGroupCreate(context, 1, &geom);
  owlGroupBuildAccel(blas);
  m_owlGroups.push_back(blas);
  owlSBTChanged();

  m_owlTraversable.handle = owlGroupGetTraversable(blas, 0);
  m_owlTraversable.valid = true;
  return m_owlTraversable;
}

template<typename P>
void DeviceBVH<P>::releaseOwl() {
  for (OWLGroup group : m_owlGroups)
    owlReleaseGroup(group);
  for (OWLGeom geom : m_owlGeoms)
    owlReleaseGeom(geom);
  m_owlGroups.clear();
  m_owlGeoms.clear();
}
#endif

template<typename P>
template<typename DST_T, typename SRC_T>
inline void DeviceBVH<P>::copyBVH(DST_T &dst, const SRC_T &src) {
#if defined(WITH_CUDA)
  dst.nodes().resize(src.nodes().size());
  dst.primitives().resize(src.primitives().size());

  CUDA_SAFE_CALL(cudaMemcpyAsync(dst.nodes().data(), src.nodes().data(),
                                 sizeof(src.nodes()[0])*src.nodes().size(),
                                 cudaMemcpyDefault,
                                 deviceState()->syncContext->copyStream));
  CUDA_SAFE_CALL(cudaMemcpyAsync(dst.primitives().data(), src.primitives().data(),
                                 sizeof(src.primitives()[0])*src.primitives().size(),
                                 cudaMemcpyDefault,
                                 deviceState()->syncContext->copyStream));
#elif defined(WITH_HIP)
  dst.nodes().resize(src.nodes().size());
  dst.primitives().resize(src.primitives().size());

  HIP_SAFE_CALL(hipMemcpyAsync(dst.nodes().data(), src.nodes().data(),
                               sizeof(src.nodes()[0])*src.nodes().size(),
                               hipMemcpyDefault,
                               deviceState()->syncContext->copyStream));
  HIP_SAFE_CALL(hipMemcpyAsync(dst.primitives().data(), src.primitives().data(),
                               sizeof(src.primitives()[0])*src.primitives().size(),
                               hipMemcpyDefault,
                               deviceState()->syncContext->copyStream));
#elif defined(WITH_OWL)
  dst.nodes().resize(src.nodes().size());
  dst.primitives().resize(src.primitives().size());

  deviceMemcpy(dst.nodes().data(), src.nodes().data(),
               sizeof(src.nodes()[0])*src.nodes().size(),
               deviceState()->syncContext);
  deviceMemcpy(dst.primitives().data(), src.primitives().data(),
               sizeof(src.primitives()[0])*src.primitives().size(),
               deviceState()->syncContext);
#else
  dst = DST_T(src);
#endif
}

template<typename P>
VisionarayGlobalState *DeviceBVH<P>::deviceState() {
  return m_state;
}

} // namespace visionaray
