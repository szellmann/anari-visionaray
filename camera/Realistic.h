// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "array/Array1D.h"
#include "Camera.h"
#include "DeviceArray.h"

namespace visionaray {

// Camera that traces rays through a system of spherical lenses
struct Realistic : public Camera
{
  Realistic(VisionarayGlobalState *s);

  void commitParameters() override;
  void finalize() override;

 private:
  // Lens elements from front to rear, lengths are in mm. A curvature radius of 0
  // is the aperture stop; thickness is the distance to the next element, and ior
  // is that of the medium behind the element
  helium::ChangeObserverPtr<Array1D> m_curvatureRadius;
  helium::ChangeObserverPtr<Array1D> m_apertureRadius;
  helium::ChangeObserverPtr<Array1D> m_thickness;
  helium::ChangeObserverPtr<Array1D> m_ior;

  float m_aspect{1.f};
  float m_filmHeight{24.f}; // mm
  float m_focusDistance{1.f}; // from the front of the lens, which is at m_pos
  float m_lensScale{.001f}; // world units per mm
  float m_fNumber{0.f}; // 0: aperture stop as wide as in the lens arrays

  HostDeviceArray<dco::LensElement> m_elements{deviceState()};
};

} // namespace visionaray
