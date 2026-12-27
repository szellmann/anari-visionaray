// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// visionaray
#include "visionaray/bvh.h"
// ours
#include "surface/geometry/Geometry.h"
#include "surface/material/Material.h"
#include "light/Light.h"
#include "DeviceBVH.h"
#include "DeviceCopyableObjects.h"

namespace visionaray {

struct VisionarayScene
{
  enum Type { World, Group, };
  Type type;

  // Surface data //
  DeviceHandleArray m_instances;
  DeviceHandleArray m_geometries;
  DeviceHandleArray m_materials;
  DeviceHandleArray m_volumes;
  DeviceHandleArray m_lights;
  HostDeviceArray<uint32_t> m_objIds;
  HostDeviceArray<unsigned> m_geomLights; // indices into m_lights, or ~0u

  // surfaces and volumes of all instances (only used if type is World!)
  unsigned m_numSurfaces{0};
  unsigned m_numVolumes{0};

  // flat list of lights (only used if type is World!)
  DeviceObjectArray<dco::LightRef> m_allLights;

  // by instance ID: where the instance's lights start in m_allLights (only
  // used if type is World!)
  HostDeviceArray<unsigned> m_instLights;

  // the lights rays can hit, as indices into m_allLights (only used if type
  // is World!)
  DeviceObjectArray<unsigned> m_hittableLights;

  // BVH over the lights with distance falloff, and the lights at infinity
  // as indices into m_allLights (only used if type is World!)
  DeviceBVH<dco::LightPrim> m_lightBVH;
  DeviceObjectArray<dco::LightCluster> m_lightClusters;
  DeviceObjectArray<unsigned> m_infiniteLights;

  // managed lights (geometry lights the scene created itself
  // and needs to make sure are properly freed when no longer needed)
  std::vector<dco::Light> m_managedLights;

  // Accels //
  DeviceBVH<dco::BLS> m_TLS;
  DeviceBVH<dco::Instance> m_worldTLS;
  aabb m_bounds;
  TimeStamp m_boundsTime{0};
  DeviceObjectArray<dco::BLS> m_BLSs;
  DeviceObjectArray<dco::Instance> m_worldBLSs;

  // Internal state //
  unsigned m_worldID{UINT_MAX};
  unsigned m_groupID{UINT_MAX};
  VisionarayGlobalState *m_state{nullptr};

  // Interface //
  VisionarayScene(Type type, VisionarayGlobalState *state);
  ~VisionarayScene();
  void commit();
  // rebuilds the list of the lights rays can hit and the light BVH, for
  // changed lights
  void updateLights();
  void reset();
  void release();
  bool isValid() const;
  bool hasLightBVH() const { return !m_lightClusters.empty(); }

  void attachInstance(dco::Instance inst, unsigned userID=~0u);
  void attachSurface(dco::Surface surf, dco::BLS bls, unsigned userID=~0u);
  void attachVolume(dco::Volume vol, dco::BLS bls, unsigned userID=~0u);
  void attachLight(dco::Light light, unsigned userID=~0u);
  aabb getBounds();
  // the kinds of rays that can hit something in this group
  unsigned intersectionMask() const;
  // the group's accel, as instances refer to it
#ifdef WITH_OWL
  dco::OwlBLASRef refBVH();
#else
  dco::TopLevelBVH<dco::BLS>::bvh_ref refBVH();
#endif
  void copyToDevice();

 private:
  void buildHittableLights();
  void buildLightBVH();
  void dispatch();

  VisionarayGlobalState *deviceState();
};

} // namespace visionaray
