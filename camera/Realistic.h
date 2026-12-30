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

  dco::Film film() const override { return m_film; }

 private:
  void finalizeFilm(float fNumber);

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

  // Film; optional. Densities of the developed negative for each development
  // time (in minutes) and log exposure (base 10, in lux seconds); vectors are for
  // color film, with layers that are sensitive to red, green and blue
  helium::ChangeObserverPtr<Array1D> m_filmLogExposure;
  helium::ChangeObserverPtr<Array1D> m_filmDevelopmentTime;
  helium::ChangeObserverPtr<Array1D> m_filmDensity;
  mat3 m_filmSensitivity; // exposures of the layers, from linear RGB
  float m_filmSpeed{100.f}; // ISO
  vec3f m_filmGranularity{0.f}; // 1000 * rms density at 48 um and density 1
  float m_filmGrainSize{10.f}; // um
  vec3f m_filmHalation{0.f}; // fraction of the light that is reflected
  float m_filmBaseThickness{130.f}; // um
  float m_filmScratches{0.f}; // 0 to 1
  int m_filmFrame{-1}; // -1: another one each time
  float m_developmentTime{0.f}; // in minutes
  float m_exposureTime{1.f/48.f}; // in seconds
  float m_luminanceScale{100.f}; // cd/m^2 per unit of radiance

  // The print film; optional. The curve is like that of the negative
  helium::ChangeObserverPtr<Array1D> m_printLogExposure;
  helium::ChangeObserverPtr<Array1D> m_printDensity;
  mat3 m_printColor; // linear RGB, from the transmittances of the layers

  HostDeviceArray<float3> m_filmCurves{deviceState()}; // negative, print
  dco::Film m_film{};
};

} // namespace visionaray
