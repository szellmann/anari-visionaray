// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// ours
#include "dco/common.h"
#include "dco/BLS.h"
#include "dco/Light.h"

namespace visionaray::dco {

// Group //

struct Group
{
  unsigned groupID;

  unsigned numBLSs;
  BLS *BLSs;
  unsigned numGeoms;
  Handle *geoms;
  unsigned numMaterials;
  Handle *materials;
  unsigned numVolumes;
  Handle *volumes;
  unsigned numLights;
  Handle *lights;
  unsigned *geomLights; // index into lights for each geom, or ~0u
  uint32_t *objIds; // surface IDs, volume IDs, etc.
  unsigned numObjIds;
};

VSNRAY_FUNC
inline Group createGroup()
{
  Group group;
  memset(&group,0,sizeof(group));
  group.groupID = UINT_MAX;
  return group;
}

// World //

struct World
{
  unsigned worldID;

  // surfaces and volumes of all instances
  unsigned numSurfaces;
  unsigned numVolumes;

  // flat list of lights with instances associated
  LightRef *allLights;

  unsigned numLights;

  // by instance ID: where the instance's lights start in allLights
  unsigned *instLights;

  // the lights rays can hit, as indices into allLights
  unsigned *hittableLights;

  unsigned numHittableLights;

  // BVH over the lights with distance falloff
  LightBVH lightBVH;

  // one per node of the light BVH
  LightCluster *lightClusters;

  // the lights at infinity, as indices into allLights
  unsigned *infiniteLights;

  unsigned numInfiniteLights;
};

VSNRAY_FUNC
inline World createWorld()
{
  World world;
  world.worldID = UINT_MAX;
  world.numSurfaces = 0u;
  world.numVolumes = 0u;
  world.allLights = nullptr;
  world.numLights = 0u;
  world.instLights = nullptr;
  world.hittableLights = nullptr;
  world.numHittableLights = 0u;
  world.lightBVH = {};
  world.lightClusters = nullptr;
  world.infiniteLights = nullptr;
  world.numInfiniteLights = 0u;
  return world;
}

} // namespace visionaray::dco
