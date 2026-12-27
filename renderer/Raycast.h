// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Renderer.h"

namespace visionaray {

struct Raycast : public Renderer
{
  Raycast(VisionarayGlobalState *s);
  ~Raycast() override;

  void commitParameters() override;
  void finalize() override;

 private:
  float m_volumeSamplingRate{0.5f};
  bool m_mergeLightBVHNodes{true};
};

} // visionaray
