// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include "Image2D.h"
#include "common.h"
#include "scene/surface/common.h"
#include "scene/surface/geometry/Geometry.h"

namespace visionaray {

Image2D::Image2D(VisionarayGlobalState *s) : Sampler(s)
{
  vsampler.type = dco::Sampler::Image2D;
}

bool Image2D::isValid() const
{
  return Sampler::isValid() && m_image;
}

void Image2D::commitParameters()
{
  Sampler::commitParameters();
  m_image = getParamObject<Array2D>("image");
  m_inAttribute =
      toAttribute(getParamString("inAttribute", "attribute0"));
  m_linearFilter = getParamString("filter", "linear") != "nearest";
  m_wrapMode1 = toAddressMode(getParamString("wrapMode1", "clampToEdge"));
  m_wrapMode2 = toAddressMode(getParamString("wrapMode2", "clampToEdge"));
  m_inTransform = getParam<mat4>("inTransform", mat4::identity());
  m_inOffset = getParam<float4>("inOffset", float4(0.f, 0.f, 0.f, 0.f));
  m_outTransform = getParam<mat4>("outTransform", mat4::identity());
  m_outOffset = getParam<float4>("outOffset", float4(0.f, 0.f, 0.f, 0.f));
}

void Image2D::finalize()
{
  updateImageData();
  vsampler.inAttribute = m_inAttribute;
  vsampler.inTransform = m_inTransform;
  vsampler.inOffset = m_inOffset;
  vsampler.outTransform = m_outTransform;
  vsampler.outOffset = m_outOffset;
#ifdef WITH_CUDA
  vsampler.asImage2D = cuda_texture_ref<vector<4, unorm<8>>, 2>(*vimage);
#elif defined(WITH_HIP)
  vsampler.asImage2D = hip_texture_ref<vector<4, unorm<8>>, 2>(*vimage);
#elif defined(WITH_OWL)
  vsampler.asImage2D = vimage->ref();
#else
  vsampler.asImage2D = texture_ref<vector<4, unorm<8>>, 2>(*vimage);
#endif

  Sampler::dispatch();
}

void Image2D::updateImageData()
{
  vimage = imageSamplerTexture<2>(m_image, m_linearFilter, {m_wrapMode1, m_wrapMode2},
      deviceState()->syncContext);
  if (!vimage) {
    reportMessage(ANARI_SEVERITY_WARNING,
        "unsupported element type Image2D sampler: %s",
        anari::toString(m_image->elementType()));
    vimage = std::make_shared<ImageSamplerTexture<2>>();
  }
}

} // namespace visionaray
