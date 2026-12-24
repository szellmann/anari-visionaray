// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifdef WITH_OWL

// std
#include <cstddef>
#include <cstring>
// visionaray
#include "visionaray/texture/texture.h"
// ours
#include "DeviceArray.h"
#include "dco/OwlTexture.h"

namespace visionaray {

// ==================================================================
// texture with its texels in an OWL buffer
//
// visionaray's texture keeps its texels in host memory, which device
// code may not read: OWL backends only guarantee that the memory of
// OWL buffers is device-visible (fakeOwl's WebGPU backend copies only
// that to the GPU). Like cuda_texture, it is made from a texture whose
// texels it copies; texture_ref views it, as it views a texture.
// Moves keep views valid: the buffer stays where it is.
// ==================================================================

template <typename T, unsigned Dim>
struct DeviceTexture : texture_base<Dim, pointer_storage<T, Dim>>
{
  using value_type = T;
  using base_type = texture_base<Dim, pointer_storage<T, Dim>>;
  enum { dimensions = Dim };
  using ref_type = texture_ref<T, Dim>;

  DeviceTexture() = default;

  DeviceTexture(const texture<T, Dim> &tex, const SyncContext::SP &syncContext)
    : base_type(tex)
  {
    size_t n = 1;
    for (unsigned d = 0; d < Dim; ++d)
      n *= tex.size()[d];
    texels = DeviceArray<T>(n);
    if (n > 0)
      deviceMemcpy((void *)texels.data(), (const void *)tex.data(), n * sizeof(T),
                   syncContext);
    this->reset(texels.data());
  }

  DeviceTexture(DeviceTexture &&) = default;
  DeviceTexture &operator=(DeviceTexture &&) = default;

  DeviceTexture(const DeviceTexture &) = delete;
  DeviceTexture &operator=(const DeviceTexture &) = delete;

 private:
  DeviceArray<T> texels;
};

#ifndef WITH_CUDA

// ==================================================================
// 2D texture as an OWLTexture, filtered by the GPU's texture units
// ==================================================================

struct OwlTexture2D
{
  OwlTexture2D() = default;

  OwlTexture2D(const texture<vector<4, unorm<8>>, 2> &tex)
  {
    handle = owlTexture2DCreate(owlDeviceContext(),
        OWL_TEXEL_FORMAT_RGBA8,
        tex.size()[0],
        tex.size()[1],
        tex.data(),
        tex.get_filter_mode() == Nearest ? OWL_TEXTURE_NEAREST : OWL_TEXTURE_LINEAR,
        addressMode(tex.get_address_mode(0)),
        addressMode(tex.get_address_mode(1)));
  }

  ~OwlTexture2D()
  {
    if (handle)
      owlTexture2DDestroy(handle);
  }

  OwlTexture2D(const OwlTexture2D &) = delete;
  OwlTexture2D &operator=(const OwlTexture2D &) = delete;

  OwlTexture2DRef ref() const
  {
    return {handle ? owlTextureGetObject(handle, 0) : 0};
  }

 private:
  static OWLTextureAddressMode addressMode(tex_address_mode mode)
  {
    switch (mode) {
    case Wrap:
      return OWL_TEXTURE_WRAP;
    case Mirror:
      return OWL_TEXTURE_MIRROR;
    case Border:
      return OWL_TEXTURE_BORDER;
    default:
      return OWL_TEXTURE_CLAMP;
    }
  }

  OWLTexture handle{nullptr};
};

#endif

} // namespace visionaray

#endif
