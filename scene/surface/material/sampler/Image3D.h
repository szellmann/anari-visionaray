// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// std
#include <memory>
// ours
#include "array/Array3D.h"
#include "common.h"

namespace visionaray {

struct Image3D : public Sampler
{
  Image3D(VisionarayGlobalState *d);

  bool isValid() const override;
  void commitParameters() override;
  void finalize() override;

 private:
  void updateImageData();

  helium::IntrusivePtr<Array3D> m_image;
  dco::Attribute m_inAttribute{dco::Attribute::None};
  tex_address_mode m_wrapMode1{Clamp};
  tex_address_mode m_wrapMode2{Clamp};
  tex_address_mode m_wrapMode3{Clamp};
  bool m_linearFilter{true};
  mat4 m_inTransform{mat4::identity()};
  float4 m_inOffset{0.f, 0.f, 0.f, 0.f};
  mat4 m_outTransform{mat4::identity()};
  float4 m_outOffset{0.f, 0.f, 0.f, 0.f};

  // Shared by the samplers with the same image, filter and wrap modes
  std::shared_ptr<ImageSamplerTexture<3>> vimage;
};

} // namespace visionaray
