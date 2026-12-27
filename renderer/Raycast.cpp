// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include "Raycast.h"

namespace visionaray {

Raycast::Raycast(VisionarayGlobalState *s) : Renderer(s)
{
  vrend.type = VisionarayRenderer::Raycast;
}

Raycast::~Raycast()
{}

void Raycast::commitParameters()
{
  Renderer::commitParameters();
  m_volumeSamplingRate = getParam<float>("volumeSamplingRate", 0.5f);
  m_mergeLightBVHNodes = getParam<bool>("mergeLightBVHNodes", true);
}

void Raycast::finalize()
{
  Renderer::finalize();

  auto safe_rcp = [](float f) { return f > 0.f ? 1.f/f : 0.f; };
  vrend.rendererState.volumeSamplingRateInv = safe_rcp(m_volumeSamplingRate);
  vrend.rendererState.mergeLightBVHNodes = m_mergeLightBVHNodes;
}

} // namespace visionaray
