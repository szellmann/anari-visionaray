// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// std
#include <string>
// ours
#include "DeviceCopyableObjects.h"
#include "dco/Film.h"
#include "Object.h"

namespace visionaray {

struct Camera : public Object
{
  Camera(VisionarayGlobalState *s);
  virtual ~Camera() = default;

  virtual void commitParameters() override;
  virtual void finalize() override;

  static Camera *createInstance(
      std::string_view type, VisionarayGlobalState *state);

  dco::Camera visionarayCamera() const { return vcam; }

  // The frame develops the image with it, if it has a curve
  virtual dco::Film film() const { return {}; }

 protected:
  dco::Camera vcam;
  vec3f m_pos;
  vec3f m_dir;
  vec3f m_up;
  box2f m_imageRegion;
  box1f m_shutter;
  std::string m_rollingShutterDirection;
  float m_rollingShutterDuration;
};

} // namespace visionaray

VISIONARAY_ANARI_TYPEFOR_SPECIALIZATION(visionaray::Camera *, ANARI_CAMERA);
