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

} // namespace visionaray

#endif
