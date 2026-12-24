// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// std
#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <type_traits>
// visionaray
#include <visionaray/math/math.h>
// ours
#include "Sampler.h"
#include "array/Array1D.h"
#include "array/Array2D.h"
#include "array/Array3D.h"
#include "DeviceTexture.h"

namespace visionaray {

static bool imageSamplerFormatSupported(ANARIDataType type)
{
  return type == ANARI_FLOAT32           ||
         type == ANARI_FLOAT32_VEC3      ||
         type == ANARI_FLOAT32_VEC4      ||
         type == ANARI_UFIXED8           ||
         type == ANARI_UFIXED8_VEC3      ||
         type == ANARI_UFIXED8_VEC4      ||
         type == ANARI_UFIXED8_RGBA_SRGB ||
         type == ANARI_UFIXED16_VEC4     ||
         type == ANARI_UFIXED16_VEC4;
}

template <typename Texture, typename Image>
inline bool imageSamplerUpdateData(Texture &tex, const Image &img)
{
  if (!imageSamplerFormatSupported(img->elementType()))
    return false;

  if (img->elementType() == ANARI_FLOAT32)
    tex.reset(img->template dataAs<float>(), PF_R32F, PF_RGBA8, AlphaIsOne);
  else if (img->elementType() == ANARI_FLOAT32_VEC2)
    tex.reset(img->template dataAs<vec2>(), PF_RG32F, PF_RGBA8, AlphaIsOne);
  else if (img->elementType() == ANARI_FLOAT32_VEC3)
    tex.reset(img->template dataAs<vec3>(), PF_RGB32F, PF_RGBA8, AlphaIsOne);
  else if (img->elementType() == ANARI_FLOAT32_VEC4)
    tex.reset(img->template dataAs<vec4>(), PF_RGBA32F, PF_RGBA8);
  else if (img->elementType() == ANARI_UFIXED8)
    tex.reset((const unorm<8> *)img->data(), PF_R8, PF_RGBA8, AlphaIsOne);
  else if (img->elementType() == ANARI_UFIXED8_VEC3)
    tex.reset((const vector<3, unorm<8>> *)img->data(),
              PF_RGB8, PF_RGBA8, AlphaIsOne);
  else if (img->elementType() == ANARI_UFIXED8_VEC4)
    tex.reset((const vector<4, unorm<8>> *)img->data());
  else if (img->elementType() == ANARI_UFIXED8_RGBA_SRGB)
    tex.reset((const vector<4, unorm<8>> *)img->data(), PF_RGBA8_SRGB, PF_RGBA8);
  else if (img->elementType() == ANARI_UFIXED16_VEC3)
    tex.reset((const vector<3, unorm<16>> *)img->data(),
              PF_RGB16UI, PF_RGBA8, AlphaIsOne);
  else if (img->elementType() == ANARI_UFIXED16_VEC4)
    tex.reset((const vector<4, unorm<16>> *)img->data(), PF_RGBA16UI, PF_RGBA8);

  return true;
}

template <unsigned Dim>
#ifdef WITH_CUDA
using ImageSamplerTexture = cuda_texture<vector<4, unorm<8>>, Dim>;
#elif defined(WITH_HIP)
using ImageSamplerTexture = hip_texture<vector<4, unorm<8>>, Dim>;
#elif defined(WITH_OWL)
using ImageSamplerTexture = std::conditional_t<Dim == 2,
    OwlTexture2D, DeviceTexture<vector<4, unorm<8>>, Dim>>;
#else
using ImageSamplerTexture = texture<vector<4, unorm<8>>, Dim>;
#endif

// The texture of an image with the given filter and wrap modes; samplers
// with the same image and modes share it. Returns an empty pointer if the
// image's element type isn't supported
template <unsigned Dim, typename Image>
inline std::shared_ptr<ImageSamplerTexture<Dim>> imageSamplerTexture(
    const Image &img,
    bool linearFilter,
    const std::array<tex_address_mode, Dim> &wrapModes,
    const SyncContext::SP &syncContext)
{
  // By image, the image's last data change, filter and wrap modes; kept
  // while samplers use them
  using Key = std::tuple<const void *,
      helium::TimeStamp,
      bool,
      std::array<tex_address_mode, Dim>>;
  static std::map<Key, std::weak_ptr<ImageSamplerTexture<Dim>>> cache;
  static std::mutex mutex;

  std::lock_guard<std::mutex> lock(mutex);

  const Key key(img.ptr, img->lastDataModified(), linearFilter, wrapModes);
  if (auto shared = cache[key].lock())
    return shared;

  // Drop the textures no sampler uses anymore
  for (auto it = cache.begin(); it != cache.end();) {
    if (it->second.expired())
      it = cache.erase(it);
    else
      ++it;
  }

  texture<vector<4, unorm<8>>, Dim> tex;
  if constexpr (Dim == 1)
    tex = texture<vector<4, unorm<8>>, 1>(img->size());
  else if constexpr (Dim == 2)
    tex = texture<vector<4, unorm<8>>, 2>(img->size().x, img->size().y);
  else
    tex = texture<vector<4, unorm<8>>, 3>(
        img->size().x, img->size().y, img->size().z);

  if (!imageSamplerUpdateData(tex, img))
    return {};

  tex.set_filter_mode(linearFilter ? Linear : Nearest);
  for (unsigned i = 0; i < Dim; ++i)
    tex.set_address_mode(i, wrapModes[i]);

#if defined(WITH_OWL) && !defined(WITH_CUDA)
  std::shared_ptr<ImageSamplerTexture<Dim>> shared;
  if constexpr (Dim == 2)
    shared = std::make_shared<OwlTexture2D>(tex);
  else
    shared = std::make_shared<ImageSamplerTexture<Dim>>(tex, syncContext);
#elif defined(WITH_CUDA) || defined(WITH_HIP)
  auto shared = std::make_shared<ImageSamplerTexture<Dim>>(tex);
#else
  auto shared = std::make_shared<ImageSamplerTexture<Dim>>(std::move(tex));
#endif
  cache[key] = shared;
  return shared;
}

} // namespace visionaray
