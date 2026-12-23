// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// std
#include <array>
#include <optional>
// ours
#include "array/Array1D.h"
#include "DeviceCopyableObjects.h"
#include "Object.h"

namespace visionaray {

struct Geometry : public Object
{
  Geometry(VisionarayGlobalState *s);
  ~Geometry() override;

  static Geometry *createInstance(
      std::string_view subtype, VisionarayGlobalState *s);

  dco::Geometry visionarayGeometry() const;
  dco::BLS visionarayBLS() const;

  virtual float surfaceArea() const;

  void commitParameters() override;
  void finalize() override;
  void markFinalized() override;

 protected:

  dco::Geometry vgeom;
  dco::BLS vBLS;

  std::optional<float4> m_uniformAttributes[5];
  std::array<helium::IntrusivePtr<Array1D>, 5> m_attributes;

  HostDeviceArray<uint8_t> vattributes[5]{
      deviceState(), deviceState(), deviceState(), deviceState(), deviceState()};

  void dispatch();
};

} // namespace visionaray

VISIONARAY_ANARI_TYPEFOR_SPECIALIZATION(visionaray::Geometry *, ANARI_GEOMETRY);
