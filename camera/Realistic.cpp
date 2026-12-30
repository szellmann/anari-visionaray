// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include "Realistic.h"

namespace visionaray {

// 22 mm wide angle lens
static const dco::LensElement g_defaultLens[] = {
  // curvature radius, aperture radius, thickness, ior
  {   35.98738f, 11.858f, 1.21638f, 1.54f  },
  {   11.69718f,  8.998f, 9.9957f,  1.f    },
  {   13.08714f,  6.182f, 5.12622f, 1.772f },
  {  -22.63294f,  4.906f, 1.76924f, 1.617f },
  {   71.05802f,  4.576f, 0.8184f,  1.f    },
  {    0.f,       4.378f, 2.27766f, 1.f    }, // aperture stop
  {   -9.58584f,  4.092f, 2.43254f, 1.617f },
  {  -11.28864f,  4.576f, 0.11506f, 1.f    },
  { -166.7765f,   5.324f, 3.09606f, 1.713f },
  {   -7.5911f,   5.720f, 1.32682f, 1.805f },
  {  -16.7662f,   5.638f, 3.98068f, 1.f    },
  {   -7.70286f,  6.710f, 1.21638f, 1.617f },
  {  -11.97328f,  8.998f, 0.f,      1.f    },
};

Realistic::Realistic(VisionarayGlobalState *s)
  : Camera(s)
  , m_curvatureRadius(this)
  , m_apertureRadius(this)
  , m_thickness(this)
  , m_ior(this)
  , m_filmLogExposure(this)
  , m_filmDevelopmentTime(this)
  , m_filmDensity(this)
  , m_printLogExposure(this)
  , m_printDensity(this)
{
  vcam.type = dco::Camera::Realistic;
}

void Realistic::commitParameters()
{
  Camera::commitParameters();
  m_curvatureRadius = getParamObject<Array1D>("curvatureRadius");
  m_apertureRadius = getParamObject<Array1D>("apertureRadius");
  m_thickness = getParamObject<Array1D>("thickness");
  m_ior = getParamObject<Array1D>("ior");
  m_aspect = getParam<float>("aspect", 1.f);
  m_filmHeight = getParam<float>("filmHeight", 24.f);
  m_focusDistance = getParam<float>("focusDistance", 1.f);
  m_lensScale = getParam<float>("lensScale", .001f);
  m_fNumber = getParam<float>("fNumber", 0.f);
  m_filmLogExposure = getParamObject<Array1D>("filmLogExposure");
  m_filmDevelopmentTime = getParamObject<Array1D>("filmDevelopmentTime");
  m_filmDensity = getParamObject<Array1D>("filmDensity");
  // A single layer is a matrix with three equal rows
  const vec3f sensitivity = getParam<vec3f>("filmSensitivity", vec3f(1.f/3.f));
  m_filmSensitivity = getParam<mat3>("filmSensitivity",
      mat3(vec3f(sensitivity.x), vec3f(sensitivity.y), vec3f(sensitivity.z)));
  m_filmSpeed = getParam<float>("filmSpeed", 100.f);
  m_filmGranularity = getParam<vec3f>("filmGranularity",
      vec3f(getParam<float>("filmGranularity", 0.f)));
  m_filmGrainSize = getParam<float>("filmGrainSize", 10.f);
  m_filmHalation = getParam<vec3f>("filmHalation",
      vec3f(getParam<float>("filmHalation", 0.f)));
  m_filmBaseThickness = getParam<float>("filmBaseThickness", 130.f);
  m_printLogExposure = getParamObject<Array1D>("printLogExposure");
  m_printDensity = getParamObject<Array1D>("printDensity");
  m_printColor = getParam<mat3>("printColor", mat3::identity());
  m_filmScratches = getParam<float>("filmScratches", 0.f);
  m_filmFrame = getParam<int>("filmFrame", -1);
  m_developmentTime = getParam<float>("developmentTime", 0.f);
  m_exposureTime = getParam<float>("exposureTime", 1.f/48.f);
  m_luminanceScale = getParam<float>("luminanceScale", 100.f);
}

void Realistic::finalize()
{
  Camera::finalize();

  if (m_curvatureRadius && m_apertureRadius && m_thickness && m_ior) {
    const size_t n = m_curvatureRadius->size();
    if (n == 0 || m_apertureRadius->size() != n || m_thickness->size() != n
        || m_ior->size() != n) {
      reportMessage(ANARI_SEVERITY_WARNING,
          "the lens arrays of the realistic camera must have the same size");
      return;
    }

    m_elements.resize(n);
    for (size_t i=0; i<n; ++i) {
      m_elements[i] = {m_curvatureRadius->beginAs<float>()[i],
                       m_apertureRadius->beginAs<float>()[i],
                       m_thickness->beginAs<float>()[i],
                       m_ior->beginAs<float>()[i]};
      if (m_elements[i].ior == 0.f) // common for aperture stops in lens files
        m_elements[i].ior = 1.f;
    }
  } else {
    if (m_curvatureRadius || m_apertureRadius || m_thickness || m_ior) {
      reportMessage(ANARI_SEVERITY_WARNING,
          "realistic camera needs 'curvatureRadius', 'apertureRadius', "
          "'thickness', and 'ior'; using the default lens");
    }
    m_elements.resize(std::size(g_defaultLens));
    m_elements.reset(g_defaultLens);
  }

  // Trace two paraxial rays from the rear element, with height y and slope u;
  // all others are linear combinations of these
  const dco::LensElement *elements = m_elements.hostPtr();
  const int n = (int)m_elements.size();
  float2 y(1.f, 0.f), u(0.f, 1.f);
  float2 yStop = y;
  int stop = n-1;
  float length = 0.f;
  for (int i=n-1; i>=0; --i) {
    if (i < n-1) {
      y += elements[i].thickness * u;
      length += elements[i].thickness;
    }
    if (elements[i].curvatureRadius == 0.f) {
      yStop = y;
      stop = i;
      continue;
    }
    const float n1 = elements[i].ior;
    const float n2 = i > 0 ? elements[i-1].ior : 1.f;
    u = (n1*u + y * ((n2-n1)/elements[i].curvatureRadius)) / n2;
  }

  // Stop down, so that the beam from an infinitely distant point that makes it
  // through has a diameter of focal length / f-number in front of the lens
  float stopRadius = elements[stop].apertureRadius;
  const float focalLength = 1.f / fabsf(u.x);
  const float height = fabsf(u.y*yStop.x - u.x*yStop.y); // at the stop, for 1 mm
  if (m_fNumber > 0.f) {
    stopRadius = fminf(stopRadius, height * focalLength / (2.f*m_fNumber));
    m_elements[stop].apertureRadius = stopRadius;
  }
  finalizeFilm(height * focalLength / (2.f*stopRadius));

  // Put the film where points at the focus distance are sharp
  const float focus = m_focusDistance / m_lensScale;
  const float filmDistance = -(y.y + focus*u.y) / (y.x + focus*u.x);
  if (!(filmDistance > 0.f)) {
    reportMessage(ANARI_SEVERITY_WARNING,
        "realistic camera can't focus at distance %f", m_focusDistance);
    return;
  }

  // The rays that make it through the aperture stop seem to pass through its
  // image, as seen from the film (exit pupil)
  const float pupilDistance = filmDistance + yStop.y/yStop.x;
  const float pupilRadius = stopRadius / fabsf(yStop.x);

  vcam.asRealisticCam.init(m_pos, m_dir, m_up, m_imageRegion,
      float2(m_filmHeight * m_aspect, m_filmHeight), m_lensScale,
      length + filmDistance, pupilDistance, pupilRadius,
      m_elements.devicePtr(), n);
}

void Realistic::finalizeFilm(float fNumber)
{
  m_film = {};
  if (!m_filmLogExposure || !m_filmDensity)
    return;

  const int numH = (int)m_filmLogExposure->size();
  const int numTimes
      = m_filmDevelopmentTime ? (int)m_filmDevelopmentTime->size() : 1;
  if (numH < 2 || numTimes < 1
      || m_filmDensity->size() != size_t(numH) * numTimes) {
    reportMessage(ANARI_SEVERITY_WARNING,
        "'filmDensity' must have an element for each 'filmDevelopmentTime' and "
        "'filmLogExposure'");
    return;
  }

  // Single densities are for black-and-white film
  auto densityAt = [](const Array1D &array, int i) {
    return array.elementType() == ANARI_FLOAT32_VEC3
        ? array.beginAs<vec3f>()[i] : vec3f(array.beginAs<float>()[i]);
  };

  // Piecewise linear, clamped: index of the segment, and position in it
  auto find = [](const float *x, int n, float v, float &frac) {
    int i = 0;
    while (i < n-2 && x[i+1] < v)
      ++i;
    frac = std::clamp((v-x[i]) / (x[i+1]-x[i]), 0.f, 1.f);
    return i;
  };

  const float *logH = m_filmLogExposure->beginAs<float>();
  int ti = 0;
  float tf = 0.f;
  if (numTimes > 1) {
    ti = find(m_filmDevelopmentTime->beginAs<float>(), numTimes,
        m_developmentTime, tf);
  }

  auto negative = [&](float h) {
    float hf;
    const int i = find(logH, numH, h, hf) * numTimes + ti;
    auto atTime = [&](int t) {
      return lerp_r(densityAt(*m_filmDensity, i+t),
          densityAt(*m_filmDensity, i+t+numTimes), hf);
    };
    return tf > 0.f ? lerp_r(atTime(0), atTime(1), tf) : atTime(0);
  };

  m_film.color = m_filmDensity->elementType() == ANARI_FLOAT32_VEC3;

  // The lab chooses the light for the print such that a gray card appears with
  // its reflectance of 18%, if exposed according to an exposure meter, which
  // aims at a luminance of 12.5 * N^2 / (exposure time * speed). For color film,
  // that is the red, green and blue light, so the gray card is gray
  const float grayDensity = -log10f(.18f);
  const vec3f grayNegative = negative(
      log10f(constants::pi<float>() / 4.f * 12.5f / m_filmSpeed));

  const int numPrint = m_printLogExposure && m_printDensity
      ? (int)std::min(m_printLogExposure->size(), m_printDensity->size()) : 0;
  auto print = [&](float density, int c) {
    if (numPrint < 2) {
      // A typical S-curve, not measured, with a contrast of 2.5; for color, an
      // approximation of Kodak Vision 2383
      const float maxDensity = m_film.color ? 4.1f : 3.1f;
      const float slope = m_film.color ? 1.75f : 1.4f;
      const float grayLogH = -log10f(maxDensity/grayDensity - 1.f) / slope;
      return maxDensity / (1.f
          + powf(10.f, -slope * (grayLogH + grayNegative[c]-density)));
    }

    const float *h = m_printLogExposure->beginAs<float>();
    int i = 0;
    while (i < numPrint-2 && densityAt(*m_printDensity, i+1)[c] < grayDensity)
      ++i;
    const float d0 = densityAt(*m_printDensity, i)[c];
    const float d1 = densityAt(*m_printDensity, i+1)[c];
    const float grayLogH = h[i] + (h[i+1]-h[i]) * (grayDensity-d0) / (d1-d0);

    float f;
    i = find(h, numPrint, grayLogH + grayNegative[c]-density, f);
    return lerp_r(densityAt(*m_printDensity, i)[c],
        densityAt(*m_printDensity, i+1)[c], f);
  };

  m_film.minLogH = logH[0];
  m_film.maxLogH = logH[numH-1];
  const int numCurve = dco::Film::CurveSize;
  m_filmCurves.resize(2*numCurve);
  for (int i=0; i<numCurve; ++i) {
    const float f = i / float(numCurve-1);
    m_filmCurves[i] = negative(lerp_r(m_film.minLogH, m_film.maxLogH, f));
    const float density = f * dco::Film::PrintRange;
    m_filmCurves[numCurve+i]
        = vec3f(print(density, 0), print(density, 1), print(density, 2));
  }
  m_film.curve = m_filmCurves.devicePtr();
  m_film.printCurve = m_film.curve + numCurve;
  m_film.printColor = m_printColor;

  // Measured through a hole with a diameter of 48 um
  m_film.granularity = m_filmGranularity * .001f
      * sqrtf(constants::pi<float>()) * 24.f;
  m_film.grainSize = m_filmGrainSize;
  m_film.pixelSize = m_filmHeight * 1000.f // of the whole image
      * fabsf(m_imageRegion.max.y - m_imageRegion.min.y);
  m_film.frame = m_filmFrame;
  m_film.scratches = fminf(fmaxf(m_filmScratches, 0.f), 1.f);
  m_film.frameHeight = m_filmHeight * 1000.f;
  m_film.halation = m_filmHalation;
  m_film.baseThickness = m_filmBaseThickness;

  // Illuminance on the film times exposure time
  m_film.exposure = m_filmSensitivity * (constants::pi<float>() / 4.f
      * m_luminanceScale / (fNumber*fNumber) * m_exposureTime);
}

} // namespace visionaray
