// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include "World.h"

namespace visionaray {

World::World(VisionarayGlobalState *s)
    : Object(ANARI_WORLD, s),
      m_zeroSurfaceData(this),
      m_zeroVolumeData(this),
      m_zeroLightData(this),
      m_instanceData(this),
      vscene(VisionarayScene::World, deviceState())
{
  m_zeroGroup = new Group(s);
  m_zeroInstance = new Instance(s);

  m_zeroInstance->setParamDirect("group", m_zeroGroup.ptr);
  // Internal objects never pass through anariCommitParameters(): mirror
  // staging into the committed snapshot so a later buffered re-commit
  // (running under a ReadCommittedScope) doesn't read an empty one.
  m_zeroInstance->snapshotParameters();
  m_zeroInstance->commitParameters();
  m_zeroInstance->finalize();

  // never any public ref to these objects
  m_zeroGroup->refDec(helium::RefType::PUBLIC);
  m_zeroInstance->refDec(helium::RefType::PUBLIC);
}

World::~World()
{
  cleanup();
}

bool World::getProperty(
    const std::string_view &name, ANARIDataType type, void *ptr, uint64_t size, uint32_t flags)
{
  if (name == "bounds" && type == ANARI_FLOAT32_BOX3) {
    if (flags & ANARI_WAIT) {
      visionaraySceneUpdate();
    }
    if (vscene.isValid()) {
      auto bounds = vscene.getBounds();
      std::memcpy(ptr, &bounds, sizeof(bounds));
      return true;
    }
  }

  return Object::getProperty(name, type, ptr, size, flags);
}

void World::commitParameters()
{
  auto l = scopeLockObject();

  m_zeroSurfaceData = getParamObject<ObjectArray>("surface");
  m_zeroVolumeData = getParamObject<ObjectArray>("volume");
  m_zeroLightData = getParamObject<ObjectArray>("light");
  m_instanceData = getParamObject<ObjectArray>("instance");
}

void World::finalize()
{
  auto l = scopeLockObject();

  cleanup();

  const bool addZeroInstance =
      m_zeroSurfaceData || m_zeroVolumeData || m_zeroLightData;
  if (addZeroInstance)
    reportMessage(
        ANARI_SEVERITY_DEBUG, "visionaray::World will add zero instance");

  if (m_zeroSurfaceData) {
    reportMessage(ANARI_SEVERITY_DEBUG,
        "visionaray::World found %zu surfaces in zero instance",
        m_zeroSurfaceData->size());
    m_zeroGroup->setParamDirect("surface", getParamDirect("surface"));
  } else
    m_zeroGroup->removeParam("surface");

  if (m_zeroVolumeData) {
    reportMessage(ANARI_SEVERITY_DEBUG,
        "visionaray::World found %zu volumes in zero instance",
        m_zeroVolumeData->size());
    m_zeroGroup->setParamDirect("volume", getParamDirect("volume"));
  } else
    m_zeroGroup->removeParam("volume");

  if (m_zeroLightData) {
    reportMessage(ANARI_SEVERITY_DEBUG,
        "visionaray::World found %zu lights in zero instance",
        m_zeroLightData->size());
    m_zeroGroup->setParamDirect("light", getParamDirect("light"));
  } else
    m_zeroGroup->removeParam("light");

  m_zeroInstance->setParam("id", getParam<uint32_t>("id", ~0u));
  m_zeroInstance->snapshotParameters(); // internal object, see World()
  // Re-commit explicitly: the zero instance observes nothing, so no buffered
  // re-commit would ever consume the staged id (it stayed at the ctor default
  // before this).
  m_zeroInstance->commitParameters();
  m_zeroInstance->finalize();

  m_zeroGroup->snapshotParameters(); // internal object, see World()
  m_zeroGroup->commitParameters();
  m_zeroGroup->finalize();

  m_instances.clear();

  if (m_instanceData) {
    std::for_each(m_instanceData->handlesBegin(),
        m_instanceData->handlesEnd(),
        [&](auto *o) {
          if (o && o->isValid())
            m_instances.push_back((Instance *)o);
        });
  }

  if (addZeroInstance)
    m_instances.push_back(m_zeroInstance.ptr);

  m_objectUpdates.lastTLSBuild = 0;
  m_objectUpdates.lastBLSReconstructCheck = 0;
  m_objectUpdates.lastBLSCommitCheck = 0;
  m_objectUpdates.lastHittableLightsBuild = 0;
}

const std::vector<Instance *> &World::instances() const
{
  return m_instances;
}

VisionarayScene &World::visionarayScene()
{
  return vscene;
}

const VisionarayScene &World::visionarayScene() const
{
  return vscene;
}

void World::visionaraySceneUpdate()
{
  rebuildBLSs();
  recommitBLSs();
  rebuildTLS();
  updateHittableLights();
}

void World::rebuildBLSs()
{
  const auto &state = *deviceState();
  if (state.objectUpdates.lastBLSReconstructSceneRequest
      < m_objectUpdates.lastBLSReconstructCheck) {
    return;
  }

  m_objectUpdates.lastTLSBuild = 0; // BLS changed, so need to build TLS
  reportMessage(ANARI_SEVERITY_DEBUG,
      "visionaray::World rebuilding %zu BLSs",
      m_instances.size());
  std::for_each(m_instances.begin(), m_instances.end(), [&](auto *inst) {
    inst->group()->visionaraySceneConstruct();
  });

  m_objectUpdates.lastBLSReconstructCheck = helium::newTimeStamp();
  m_objectUpdates.lastBLSCommitCheck = helium::newTimeStamp();
}

void World::recommitBLSs()
{
  const auto &state = *deviceState();
  if (state.objectUpdates.lastBLSCommitSceneRequest
      < m_objectUpdates.lastBLSCommitCheck) {
    return;
  }

  m_objectUpdates.lastTLSBuild = 0; // BLS changed, so need to build TLS
  reportMessage(ANARI_SEVERITY_DEBUG,
      "visionaray::World recommitting %zu BLSs",
      m_instances.size());
  std::for_each(m_instances.begin(), m_instances.end(), [&](auto *inst) {
    inst->group()->visionaraySceneCommit();
  });

  m_objectUpdates.lastBLSCommitCheck = helium::newTimeStamp();
}

void World::rebuildTLS()
{
  const auto &state = *deviceState();
  if (state.objectUpdates.lastTLSReconstructSceneRequest
      < m_objectUpdates.lastTLSBuild) {
    return;
  }

  reportMessage(ANARI_SEVERITY_DEBUG,
      "visionaray::World rebuilding TLS over %zu instances",
      m_instances.size());

  vscene.reset();

  std::for_each(m_instances.begin(), m_instances.end(), [&](auto *i) {
    if (i && i->isValid()
        && (!i->group()->surfaces().empty() || !i->group()->volumes().empty()
            || !i->group()->lights().empty())) {
      i->visionarayInstanceUpdate();
      vscene.attachInstance(i->visionarayInstance(), i->id());
    } else if (i->group()->surfaces().empty() && i->group()->volumes().empty()
        && !i->group()->lights().empty()) {
      // Only lights - these will not end up on a valid instance
      // (as there's no BLS), therefore add them here
      // TODO: we should transform those lights..
      std::for_each(i->group()->lights().begin(),
          i->group()->lights().end(),
          [&](auto *o) {
            auto *l = (Light *)o;
            if (l && l->isValid()) {
              vscene.attachLight(l->visionarayLight());
            } else {
              reportMessage(
                  ANARI_SEVERITY_DEBUG, "    visionaray::Light is invalid");
            }
          });
    } else {
      if (i->group()->surfaces().empty()) {
        reportMessage(ANARI_SEVERITY_DEBUG,
            "visionaray::World rejecting empty surfaces in instance(%p) "
            "when building TLS",
            i);
      } else {
        reportMessage(ANARI_SEVERITY_DEBUG,
            "visionaray::World rejecting invalid surfaces in instance(%p) "
            "when building TLS",
            i);
      }
    }
  });

  vscene.commit(); // also builds the list of hittable lights
  m_objectUpdates.lastTLSBuild = helium::newTimeStamp();
  m_objectUpdates.lastHittableLightsBuild = helium::newTimeStamp();
}

void World::updateHittableLights()
{
  // lights changed since the list was built
  const auto &state = *deviceState();
  if (state.objectUpdates.lastLightCommit
      < m_objectUpdates.lastHittableLightsBuild) {
    return;
  }

  vscene.updateHittableLights();
  m_objectUpdates.lastHittableLightsBuild = helium::newTimeStamp();
}

void World::cleanup()
{
  vscene.release();
}

} // namespace visionaray

VISIONARAY_ANARI_TYPEFOR_DEFINITION(visionaray::World *);
