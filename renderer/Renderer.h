// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "DeviceArray.h"
#include "DeviceTexture.h"
#include "Object.h"
#include "array/Array1D.h"
#include "array/Array2D.h"
#include "scene/volume/spatial_field/SpatialField.h"
#include "scene/volume/Volume.h"
// impls
#include "Raycast_impl.h"
#include "Pathtrace_impl.h"

namespace visionaray {

struct VisionarayRenderer
{
  enum Type { Raycast, Pathtrace, };
  Type type;

  void renderFrame(const dco::Frame &frame,
                   const dco::Camera &cam,
                   uint2 size,
                   VisionarayGlobalState *state,
                   unsigned worldID, int frameID);

#ifdef WITH_OWL
  void taaPass(const dco::Frame &frame, int pass);
#endif

  VSNRAY_FUNC
  constexpr bool stochasticRendering() const {
    if (type == Raycast) {
      return asRaycast.stochasticRendering;
    } else if (type == Pathtrace) {
      return asPathtrace.stochasticRendering;
    }
    return type != Raycast;
  }

  VSNRAY_FUNC
  bool taa() const {
    return type == Pathtrace && rendererState.taaEnabled;
  }

  VSNRAY_FUNC
  int sampleLimit() const {
    return rendererState.sampleLimit;
  }

  union {
    VisionarayRendererRaycast   asRaycast;
    VisionarayRendererPathtrace asPathtrace;
  };

  RendererState rendererState;
};

struct Renderer : public Object
{
  Renderer(VisionarayGlobalState *s);
  virtual ~Renderer() = default;

  virtual void commitParameters() override;
  virtual void finalize() override;

  static Renderer *createInstance(
      std::string_view subtype, VisionarayGlobalState *d);

  VisionarayRenderer &visionarayRenderer() { return vrend; }
  const VisionarayRenderer &visionarayRenderer() const { return vrend; }

  bool stochasticRendering() const { return vrend.stochasticRendering(); }

 protected:
  helium::ChangeObserverPtr<Array1D> m_clipPlanes;
  HostDeviceArray<float4> m_clipPlanesOnDevice{deviceState()};
#ifdef WITH_CUDA
  cuda_texture<vector<4, unorm<8>>, 2> m_bgTexture;
#elif defined(WITH_HIP)
  hip_texture<vector<4, unorm<8>>, 2> m_bgTexture;
#elif defined(WITH_OWL)
  DeviceTexture<vector<4, unorm<8>>, 2> m_bgTexture;
#else
  texture<vector<4, unorm<8>>, 2> m_bgTexture;
#endif
  VisionarayRenderer vrend;

  helium::IntrusivePtr<Array2D> m_bgImage;
  float4 m_bgColor{float3{0.f}, 1.f};
  float3 m_ambientColor{1.f, 1.f, 1.f};
  float m_ambientRadiance{0.2f};
  std::string m_renderMode{"default"};
  bool m_gradientShading{false};
  bool m_heatMapEnabled{false};
  float m_heatMapScale{0.1f};
};

} // namespace visionaray

VISIONARAY_ANARI_TYPEFOR_SPECIALIZATION(visionaray::Renderer *, ANARI_RENDERER);
