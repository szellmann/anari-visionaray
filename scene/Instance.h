// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// std
#include <optional>
// ours
#include "Group.h"

namespace visionaray {

struct Instance : public Object
{
  Instance(VisionarayGlobalState *s);
  ~Instance() override;

  static Instance *createInstance(
      std::string_view subtype, VisionarayGlobalState *s);

  void commitParameters() override;
  void finalize() override;
  void markFinalized() override;
  bool isValid() const override;


  uint32_t id() const;

  const Group *group() const;
  Group *group();

  dco::Instance visionarayInstance() const;
  virtual void visionarayInstanceUpdate();

 protected:
  mat4 m_xfm;
  helium::ChangeObserverPtr<Array1D> m_xfmArray;

  uint32_t m_id{~0u};
  helium::ChangeObserverPtr<Array1D> m_idArray;

  std::optional<float4> m_uniformAttributes[5];

  helium::IntrusivePtr<Group> m_group;

  dco::Instance vinstance;

  HostDeviceArray<mat4> m_xfms{deviceState()};
  HostDeviceArray<mat3> m_normalXfms{deviceState()};
  HostDeviceArray<mat3> m_affineInv{deviceState()};
  HostDeviceArray<vec3> m_transInv{deviceState()};

  // needs the BVH of the group to be up to date
  void updateBounds();
  void dispatch();
};

} // namespace visionaray

VISIONARAY_ANARI_TYPEFOR_SPECIALIZATION(visionaray::Instance *, ANARI_INSTANCE);
