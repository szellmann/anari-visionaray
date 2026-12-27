// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// ours
#include "VisionarayScene.h"

namespace visionaray {

#ifndef WITH_OWL
// The BVH the TLS and the group BVHs use (dco::TopLevelBVH)
template <typename P>
static typename dco::TopLevelBVH<P>::bvh_ref topLevelBVH(DeviceBVH<P> &bvh)
{
#if defined(WITH_CUDA) || defined(WITH_HIP)
  return bvh.deviceBVH2();
#elif defined(WITH_AVX2)
  return bvh.deviceBVH8();
#else
  return bvh.deviceBVH4();
#endif
}
#endif

VisionarayScene::VisionarayScene(
    VisionarayScene::Type type, VisionarayGlobalState *state)
  : type(type), m_state(state), m_TLS(state), m_worldTLS(state),
    m_instances(state), m_geometries(state),
    m_materials(state), m_volumes(state),
    m_lights(state), m_objIds(state), m_geomLights(state),
    m_allLights(state), m_instLights(state), m_hittableLights(state),
    m_lightBVH(state), m_lightClusters(state), m_infiniteLights(state),
    m_BLSs(state),
    m_worldBLSs(state)
{
  m_bounds.invalidate();
  reset();
}

VisionarayScene::~VisionarayScene()
{
  if (type == World) {
    deviceState()->dcos.TLSs.free(m_worldID);
    deviceState()->dcos.worlds.free(m_worldID);
  }
  deviceState()->dcos.groups.free(m_groupID);
}

void VisionarayScene::commit()
{
  if (type == World) {
    // Build TLS
    if (!m_worldBLSs.empty()) {
      unsigned flags = BVH_FLAG_PREFER_FAST_BUILD | BVH_FLAG_NO_STREAM_SYNCHRONIZE;
#ifdef WITH_CUDA
      // High quality for the first build only: that builder runs on the CPU
      // and is too slow for scenes whose instances keep changing
      if (m_worldTLS.lastUpdateTime() == 0)
        flags &= ~BVH_FLAG_PREFER_FAST_BUILD;
#endif
      m_worldTLS.update(m_worldBLSs.devicePtr(), m_worldBLSs.size(), flags);
    }

    m_numSurfaces = 0;
    m_numVolumes = 0;

    // Build flat list of lights
    m_allLights.clear();
    m_instLights.clear();

    // world lights
    for (unsigned i=0; i<m_lights.size(); ++i)
      m_allLights.alloc({m_lights[i], ~0u, ~0u});

    // instanced lights; also count the surfaces and volumes
    for (const dco::Handle &instID : m_instances) {
      if (!dco::validHandle(instID)) continue;

      const dco::Instance &inst = deviceState()->dcos.instances[instID];

      if (!dco::validHandle(inst.groupID)) continue;
      dco::Group group = deviceState()->dcos.groups[inst.groupID];

      m_numSurfaces += group.numGeoms;
      m_numVolumes += group.numVolumes;

      const auto lights = hostCopy(group.lights, group.numLights,
                                   deviceState()->syncContext);
      m_instLights.set(inst.instID, m_allLights.size(), ~0u);
      for (unsigned i=0; i<group.numLights; ++i)
        m_allLights.alloc({lights[i], inst.instID, ~0u});
    }

    buildHittableLights();
    buildLightBVH();
  } else {
    // Build TLS
    if (!m_BLSs.empty()) {
      m_TLS.update(m_BLSs.devicePtr(),m_BLSs.size(),
                   BVH_FLAG_PREFER_FAST_BUILD | BVH_FLAG_NO_STREAM_SYNCHRONIZE);
    }
  }

  dispatch();
}

void VisionarayScene::updateLights()
{
  if (type != World)
    return;

  buildHittableLights();
  buildLightBVH();
  dispatch();
}

void VisionarayScene::release()
{
  m_instances.clear();
  m_geometries.clear();
  m_materials.clear();
  m_volumes.clear();
  m_lights.clear();
  m_objIds.clear();
  m_geomLights.clear();
  m_BLSs.clear();
  m_worldBLSs.clear();
  m_allLights.clear();
  m_instLights.clear();
  m_hittableLights.clear();
  m_lightClusters.clear();
  m_infiniteLights.clear();
  for (auto vlight : m_managedLights) {
    deviceState()->dcos.lights.free(vlight.lightID);
  }
  m_managedLights.clear();
}

void VisionarayScene::reset()
{
  release();

  if (type == World) {
    m_worldID = deviceState()->dcos.TLSs.alloc({});
    deviceState()->dcos.worlds.alloc(dco::createWorld());
  }
  m_groupID = deviceState()->dcos.groups.alloc(dco::createGroup());
}

bool VisionarayScene::isValid() const
{
  if (type == World)
    return m_worldTLS.lastRebuildTime() > m_worldTLS.lastUpdateTime();
  else
    return m_TLS.lastRebuildTime() > m_TLS.lastUpdateTime();
}

aabb VisionarayScene::getBounds()
{
  // bounds that were valid when commit was called:
  const TimeStamp rebuildTime = type == World
      ? m_worldTLS.lastRebuildTime() : m_TLS.lastRebuildTime();
  // Getting them from the BVH can mean to copy them from the device
  if (m_boundsTime != rebuildTime) {
    m_bounds = type == World ? m_worldTLS.getBounds() : m_TLS.getBounds();
    m_boundsTime = rebuildTime;
  }
  return m_bounds;
}

unsigned VisionarayScene::intersectionMask() const
{
  return (m_geometries.empty() ? 0u : (unsigned)Ray::AnySurface)
       | (m_volumes.empty() ? 0u : (unsigned)Ray::AnyVolume);
}

void VisionarayScene::attachInstance(dco::Instance inst, unsigned userID)
{
  size_t instID = m_instances.size();

  m_instances.set(instID, inst.instID, ~0u);
  m_objIds.set(instID, userID, ~0u); // TODO: separate inst/geom

  if (!dco::hasGroupBounds(inst))
    return;

  m_worldBLSs.alloc(inst);
}

void VisionarayScene::attachSurface(dco::Surface surf, dco::BLS bls, unsigned userID)
{
  if (!dco::validHandle(surf.geomID))
    return;

  size_t objID = m_geometries.size();

  dco::Geometry geom = deviceState()->dcos.geometries[surf.geomID];

  if (geom.primitives.len == 0)
    return;

  m_geometries.set(objID, geom.geomID, ~0u);
  m_geomLights.set(objID, ~0u, ~0u);
  m_objIds.set(objID, userID, ~0u);

  // That's the ID local to the group the volume is in
  // (this object):
  bls.localID = objID;
  // now add the BLS to our group:
  bls.blsID = m_BLSs.alloc(bls);

  if (!dco::validHandle(surf.matID))
    return;

  dco::Material mat = deviceState()->dcos.materials[surf.matID];

  m_materials.set(objID, mat.matID, ~0u);

  if (mat.isEmissive()) {
    dco::Light light = dco::createLight();
    light.lightID = deviceState()->dcos.lights.alloc(light);
    light.type = dco::Light::Geometry;
    // these must be geom.geomID and mat.matID: surf.{geomID|matID}
    // would be relative to this group but we need global IDs:
    light.asGeometry.geomID = geom.geomID;
    light.asGeometry.matID = mat.matID;
    deviceState()->dcos.lights.update(light.lightID, light);
    m_geomLights.set(objID, m_lights.size(), ~0u);
    attachLight(light, ~0u);
    m_managedLights.push_back(light);
  }
}

void VisionarayScene::attachVolume(dco::Volume vol, dco::BLS bls, unsigned userID)
{
  size_t objID = m_volumes.size();

  m_volumes.set(objID, vol.volID, ~0u);
  m_objIds.set(objID, userID, ~0u);

  // That's the ID local to the group the volume is in
  // (this object):
  bls.localID = objID;
  // now add the BLS to our group:
  bls.blsID = m_BLSs.alloc(bls);

  dco::Material mat = dco::createMaterial(); // invalid!
  if (vol.gradientShading) {
    mat.type = dco::Material::Matte;
    mat.asMatte.color = dco::createMaterialParamRGB();
    mat.asMatte.color.rgb = float3(1,1,1);
  }
  mat.matID = deviceState()->dcos.materials.alloc(mat);

  m_materials.set(objID, mat.matID, ~0u);
}

void VisionarayScene::attachLight(dco::Light light, unsigned userID)
{
  size_t objID = m_lights.size();
  m_lights.set(objID, light.lightID, ~0u);
}

#ifdef WITH_OWL
dco::OwlBLASRef VisionarayScene::refBVH()
{
  assert(type == Group);
  return m_TLS.deviceOwlAccel();
}
#else
dco::TopLevelBVH<dco::BLS>::bvh_ref VisionarayScene::refBVH()
{
  assert(type == Group);
  return topLevelBVH(m_TLS);
}
#endif

void VisionarayScene::copyToDevice()
{
  // Upload/set accessible pointers
  m_state->onDevice.TLSs = m_state->dcos.TLSs.devicePtr();
  m_state->onDevice.worlds = m_state->dcos.worlds.devicePtr();
  m_state->onDevice.groups = m_state->dcos.groups.devicePtr();
  m_state->onDevice.surfaces = m_state->dcos.surfaces.devicePtr();
  m_state->onDevice.instances = m_state->dcos.instances.devicePtr();
  m_state->onDevice.geometries = m_state->dcos.geometries.devicePtr();
  m_state->onDevice.materials = m_state->dcos.materials.devicePtr();
  m_state->onDevice.samplers = m_state->dcos.samplers.devicePtr();
  m_state->onDevice.volumes = m_state->dcos.volumes.devicePtr();
  m_state->onDevice.spatialFields = m_state->dcos.spatialFields.devicePtr();
  m_state->onDevice.lights = m_state->dcos.lights.devicePtr();
}

void VisionarayScene::buildHittableLights()
{
  m_hittableLights.clear();
  for (unsigned i=0; i<m_allLights.size(); ++i) {
    // as stored: transforms don't change type or radius
    const dco::Light &light
        = deviceState()->dcos.lights[m_allLights[i].lightID];
    if (light.type == dco::Light::HDRI || light.type == dco::Light::Quad
        || (light.type == dco::Light::Point
            && light.asPoint.radius >= FLT_MIN)) {
      m_hittableLights.alloc(i);
    }
  }
}

// World space bounds and (approximate) intensity of a light
static dco::LightPrim makeLightPrim(const dco::Light &light,
                               const mat4 &xfm,
                               const DeviceCopyableObjects &dcos)
{
  dco::LightPrim prim;
  prim.bounds.invalidate();
  prim.intensity = float3(0.f);
  prim.orientation = mat3::identity() * (1.f/3.f);
  prim.isSpot = light.type == dco::Light::Spot;

  // Surfaces emit to both sides; as seen from a random direction, they have
  // half their area
  if (light.type == dco::Light::Point) {
    const auto &point = light.asPoint;
    const float3 center = (xfm * float4(point.position,1.f)).xyz();
    prim.bounds.insert(center-float3(point.radius));
    prim.bounds.insert(center+float3(point.radius));
    prim.intensity = point.color * point.lightIntensity;
  } else if (light.type == dco::Light::Spot) {
    prim.bounds.insert((xfm * float4(light.asSpot.position,1.f)).xyz());
    prim.intensity = light.asSpot.color * light.asSpot.lightIntensity;
  } else if (light.type == dco::Light::Quad) {
    const dco::Light quad = dco::xfmLight(light, xfm);
    prim.bounds = get_bounds(quad.asQuad.geometry());
    prim.intensity = quad.asQuad.radiance(float3(0.f))
        * area(quad.asQuad.geometry()) * .5f;
    prim.orientation = outerProduct(normalize(
        cross(quad.asQuad.geometry().e1, quad.asQuad.geometry().e2)));
  } else if (light.type == dco::Light::Geometry) {
    const dco::Geometry &geom = dcos.geometries[light.asGeometry.geomID];
    const dco::Material &mat = dcos.materials[light.asGeometry.matID];
    if (geom.surfaceArea > 0.f) {
      for (const vec3 &v : compute_vertices(geom.bounds))
        prim.bounds.insert((xfm * float4(v,1.f)).xyz());
      const float scale = cbrtf(fabsf(det(top_left(xfm))));
      prim.intensity = mat.asPhysicallyBased.emissive.rgb
          * geom.surfaceArea * scale * scale * .5f;
      const mat3 nxfm = transpose(inverse(top_left(xfm)));
      const mat3 o = nxfm * geom.orientation * transpose(nxfm);
      prim.orientation = o * (1.f/(o(0,0)+o(1,1)+o(2,2)));
    }
  }
  return prim;
}

void VisionarayScene::buildLightBVH()
{
  m_lightClusters.clear();
  m_infiniteLights.clear();

  const auto &dcos = deviceState()->dcos;

  std::vector<dco::LightPrim> prims;
  for (unsigned i=0; i<m_allLights.size(); ++i) {
    dco::LightRef ref = m_allLights[i];
    ref.nodeID = ~0u;
    m_allLights.update(i, ref);

    const dco::Light &light = dcos.lights[ref.lightID];
    if (light.type == dco::Light::Directional || light.type == dco::Light::HDRI) {
      m_infiniteLights.alloc(i);
      continue;
    }

    const mat4 xfm = dco::validHandle(ref.instID)
        ? dcos.instances[ref.instID].hostXfms[0] : mat4::identity();
    dco::LightPrim prim = makeLightPrim(light, xfm, dcos);
    prim.lightID = i;
    if (max_element(prim.intensity) > 0.f)
      prims.push_back(prim);
  }

  if (prims.empty())
    return;

  m_lightBVH.update(prims.data(), prims.size(), BVH_FLAG_NO_STREAM_SYNCHRONIZE);

  const dco::LightAccel::BVH lightBVH = m_lightBVH.deviceBVH2();
  const auto nodes = hostCopy(lightBVH.nodes(), lightBVH.num_nodes(),
                              deviceState()->syncContext);
  const auto leaves = hostCopy(lightBVH.primitives(), lightBVH.num_primitives(),
                               deviceState()->syncContext);

  // Bottom up; the builder stores children behind their parents
  std::vector<dco::LightCluster> clusters(nodes.size());
  for (size_t i=nodes.size(); i-- > 0;) {
    dco::LightCluster &cluster = clusters[i];
    if (nodes[i].is_leaf()) {
      const dco::LightPrim &prim = leaves[nodes[i].get_first_primitive()];
      cluster.position = prim.bounds.center();
      cluster.variance = norm2(prim.bounds.size())/12.f; // as if evenly filled
      cluster.intensity = prim.intensity;
      cluster.falloff = prim.orientation;
      cluster.hasSpot = prim.isSpot;

      dco::LightRef ref = m_allLights[prim.lightID];
      ref.nodeID = i;
      m_allLights.update(prim.lightID, ref);
    } else {
      dco::LightCluster &l = clusters[nodes[i].get_child(0)];
      dco::LightCluster &r = clusters[nodes[i].get_child(1)];
      l.parent = r.parent = i;
      const float wl = max_element(l.intensity), wr = max_element(r.intensity);
      cluster.position = lerp_r(l.position, r.position, wr/(wl+wr));
      cluster.variance = (wl*(l.variance+norm2(l.position-cluster.position))
          + wr*(r.variance+norm2(r.position-cluster.position))) / (wl+wr);
      cluster.intensity = l.intensity + r.intensity;
      cluster.falloff = l.falloff*(wl/(wl+wr)) + r.falloff*(wr/(wl+wr));
      cluster.hasSpot = l.hasSpot || r.hasSpot;
    }
  }

  // Top down
  clusters[0].next = 0;
  for (size_t i=0; i<nodes.size(); ++i) {
    if (nodes[i].is_inner()) {
      clusters[nodes[i].get_child(0)].next = nodes[i].get_child(1);
      clusters[nodes[i].get_child(1)].next = clusters[i].next;
    }
    // So far, falloff is the mean orientation. Scale it so the intensity is right
    // on average: by 4 for flat surfaces, and by 3 if all directions are the same
    mat3 &o = clusters[i].falloff;
    const float anisotropy = norm2(o.col0) + norm2(o.col1) + norm2(o.col2);
    o = o * (2.5f + 1.5f*anisotropy);
    m_lightClusters.alloc(clusters[i]);
  }
}

void VisionarayScene::dispatch()
{
  // Dispatch world
  if (type == World) {
#ifdef WITH_OWL
    deviceState()->dcos.TLSs.update(m_worldID, m_worldTLS.deviceOwlAccel());
#else
    deviceState()->dcos.TLSs.update(m_worldID, topLevelBVH(m_worldTLS));
#endif

    dco::World world = dco::createWorld(); // TODO: move TLS and EPS in here!
    world.numSurfaces = m_numSurfaces;
    world.numVolumes = m_numVolumes;
    world.allLights = m_allLights.devicePtr();

    world.numLights = (unsigned)m_allLights.size();

    world.instLights = m_instLights.devicePtr();

    world.hittableLights = m_hittableLights.devicePtr();

    world.numHittableLights = (unsigned)m_hittableLights.size();

    if (!m_lightClusters.empty()) {
      world.lightAccel.bvh = m_lightBVH.deviceBVH2();
      world.lightAccel.clusters = m_lightClusters.devicePtr();
      world.lightAccel.infiniteLights = m_infiniteLights.devicePtr();
      world.lightAccel.numInfiniteLights = (unsigned)m_infiniteLights.size();
    }

    m_state->dcos.worlds.update(m_worldID, world);
  }

  // Dispatch group
  if (type == Group) {
    dco::Group group = dco::createGroup();
    group.groupID = m_groupID;
    group.numBLSs = m_BLSs.size();
    group.BLSs = m_BLSs.devicePtr();
    group.numGeoms = m_geometries.size();
    group.geoms = m_geometries.devicePtr();
    group.numMaterials = m_materials.size();
    group.materials = m_materials.devicePtr();
    group.numVolumes = m_volumes.size();
    group.volumes = m_volumes.devicePtr();
    group.numLights = m_lights.size();
    group.lights = m_lights.devicePtr();
    group.geomLights = m_geomLights.devicePtr();
    group.objIds = m_objIds.devicePtr();
    group.numObjIds = m_objIds.size();
    m_state->dcos.groups.update(m_groupID, group);
  }
}

VisionarayGlobalState *VisionarayScene::deviceState()
{
  return m_state;
}

} // namespace visionaray
