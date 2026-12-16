// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// std
#include <cstdlib>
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
#include "dco/OwlAccel.h"
#include "OwlContext.h"
// the OWL accels' device programs (see DeviceBVH_optix.cu)
extern "C" char DeviceBVH_optix_ptx[];
#endif

#define BVH_FLAG_ENABLE_SPATIAL_SPLITS 1
#define BVH_FLAG_PREFER_FAST_BUILD     2
#define BVH_FLAG_NO_STREAM_SYNCHRONIZE 4

namespace visionaray {

#ifdef WITH_OWL
// Names of the bounds and intersect programs of OWL user geometries over
// primitives P (see DeviceBVH_optix.cu)
template <typename P>
struct OwlAccelPrograms;

template <>
struct OwlAccelPrograms<dco::Instance>
{
  static constexpr const char *bounds = "InstanceBounds";
  static constexpr const char *intersect = "InstanceIntersect";
};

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

// The user geometry type over primitives P; created once per type
template <typename P>
inline OWLGeomType owlAccelGeomType()
{
  static OWLGeomType type = []() {
    OWLContext context = owlDeviceContext();
    OWLVarDecl vars[] = {
      { "prims", OWL_RAW_POINTER, OWL_OFFSETOF(dco::OwlAccelGeomData<P>, prims) },
      { nullptr }
    };
    OWLGeomType t = owlGeomTypeCreate(
        context, OWL_GEOM_USER, sizeof(dco::OwlAccelGeomData<P>), vars, -1);
    owlGeomTypeSetBoundsProg(t, owlAccelModule(), OwlAccelPrograms<P>::bounds);
    owlGeomTypeSetIntersectProg(
        t, 0, owlAccelModule(), OwlAccelPrograms<P>::intersect);
    owlProgramsChanged();
    return t;
  }();
  return type;
}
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
  typedef bvh<P> DeviceBVH2;
  typedef bvh4<P> DeviceBVH4;
  typedef bvh8<P> DeviceBVH8;
  typedef cwbvh<P> DeviceCWBVH;
#endif

  DeviceBVH(VisionarayGlobalState *s);

  void update(const P *prims, unsigned numPrims, unsigned flags);

  //=======================================================
  // get device refs, *rebuild BVHs* if outdated
  //=======================================================
  typename DeviceBVH2::bvh_ref  deviceBVH2();
  typename DeviceBVH4::bvh_ref  deviceBVH4();
  typename DeviceBVH8::bvh_ref  deviceBVH8();
  typename DeviceCWBVH::bvh_ref deviceCWBVH();
#ifdef WITH_OWL
  // OWL user geometry accel over the primitives, traversed with
  // optixTrace() (see dco/OwlAccel.h)
  typedef dco::OwlAccelRef<P> DeviceOwlAccelRef;
  DeviceOwlAccelRef deviceOwlAccel();
#endif

  //=======================================================
  // get BVH bounds, *no BVH rebuilds* (unless only an OWL
  // accel was built, which doesn't provide its bounds)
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
  // created on first build, reused by later rebuilds (not released yet)
  OWLGeom           m_owlGeom{nullptr};
  OWLGroup          m_owlGroup{nullptr};
  DeviceOwlAccelRef m_owlAccel;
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
{}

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
  // OWL doesn't provide the bounds of its accels: if no other BVH was
  // built, build the (device) BVH2 for them
  if (m_owlAccel.num_primitives()
      && !m_hostBVH2.num_nodes() && !m_hostBVH4.num_nodes()
      && !m_hostBVH8.num_nodes() && !m_hostCWBVH.num_nodes()
      && !m_deviceBVH2.num_nodes() && !m_deviceBVH4.num_nodes()
      && !m_deviceBVH8.num_nodes() && !m_deviceCWBVH.num_nodes()) {
    rebuildDeviceBVH2();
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
    rebuildHostBVH2();

    copyBVH(m_deviceBVH2, m_hostBVH2);
  }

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

  if (m_numPrimitives == 0) {
    m_owlAccel = {};
    m_deviceRebuild.OWL = newTimeStamp();
    return;
  }

  OWLContext context = owlDeviceContext();
  if (!m_owlGeom) {
    m_owlGeom = owlGeomCreate(context, owlAccelGeomType<P>());
    m_owlGroup = owlUserGeomGroupCreate(context, 1, &m_owlGeom);
  }

  // the primitives are in device memory already
  owlGeomSetPrimCount(m_owlGeom, m_numPrimitives);
  owlGeomSetPointer(m_owlGeom, "prims", m_primitives);

  owlBuildProgramsIfChanged();
  owlGroupBuildAccel(m_owlGroup);
  owlSBTChanged();

  m_owlAccel.handle = owlGroupGetTraversable(m_owlGroup, 0);
  m_owlAccel.numPrims = m_numPrimitives;

  m_deviceRebuild.OWL = newTimeStamp();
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
#else
  dst = DST_T(src);
#endif
}

template<typename P>
VisionarayGlobalState *DeviceBVH<P>::deviceState() {
  return m_state;
}

} // namespace visionaray
