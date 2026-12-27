// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// visionaray
#include "visionaray/matrix_camera.h"
#include "visionaray/thin_lens_camera.h"
// ours
#include "dco/common.h"

namespace visionaray::dco {

// Element of the lens system of the realistic camera //

struct LensElement
{
  float curvatureRadius; // 0: aperture stop
  float apertureRadius;
  float thickness;
  float ior;
};

// Camera //

struct Camera
{
  enum Type { Matrix, Pinhole, Omni, Ortho, Realistic, Unknown, };
  Type type;
  unsigned camID;
  box1 shutter;
  float rollingShutterDuration;
  enum RollingShutterDirection { Down, Up, Right, Left, None, } rollingShutterDirection;
  union {
    matrix_camera asMatrixCam;

    struct {
      void init(float3 pos, float3 dir, float3 up, float fovy, float aspect, float nearPlane,
                float farPlane, box2f image_region, float lensRadius, float focalDistance)
      {
        this->pos  = pos;
        this->dir  = dir;
        this->up   = up;
        this->fovy = fovy;
        this->aspect = aspect;
        this->nearPlane = nearPlane;
        this->farPlane = farPlane;
        this->image_region = image_region;
        this->lensRadius = lensRadius;
        this->focalDistance = focalDistance;

        float3 f = normalize(-dir);
        float3 s = normalize(cross(up,f));
        float3 u =           cross(f,s);

        U = s * tanf(fovy*0.5f) * aspect;
        V = u * tanf(fovy*0.5f);
        W = -f;

        view = mat4(
            s.x, u.x, f.x, 0.0f,
            s.y, u.y, f.y, 0.0f,
            s.z, u.z, f.z, 0.0f,
            -dot(pos, s), -dot(pos, u), -dot(pos, f), 1.0f
            );

        float fd = cot(fovy * 0.5f);

        proj(0, 0) = fd / aspect;
        proj(0, 1) = 0.0f;
        proj(0, 2) = 0.0f;
        proj(0, 3) = 0.0f;

        proj(1, 0) = 0.0f;
        proj(1, 1) = fd;
        proj(1, 2) = 0.0f;
        proj(1, 3) = 0.0f;

        proj(2, 0) = 0.0f;
        proj(2, 1) = 0.0f;
        proj(2, 2) = (farPlane + nearPlane) / (nearPlane - farPlane);
        proj(2, 3) = (2.0f * farPlane * nearPlane) / (nearPlane - farPlane);

        proj(3, 0) = 0.0f;
        proj(3, 1) = 0.0f;
        proj(3, 2) = -1.0f;
        proj(3, 3) = 0.0f;
      }

      template <typename RNG>
      VSNRAY_FUNC
      inline Ray primary_ray(Ray/**/, RNG &rng, float x, float y, float width, float height) const
      {
        float2 screen((x+0.5f)/width, (y+0.5f)/height);
        screen = (float2(1.f) - screen) * image_region.min + screen * image_region.max;

        float u = 2.f * screen.x - 1.f;
        float v = 2.f * screen.y - 1.f;

        Ray r;
        r.ori = pos;
        r.dir = normalize(U*u+V*v+W);
        r.tmin = nearPlane / dot(r.dir,this->dir);
        r.tmax = farPlane < FLT_MAX ? farPlane / dot(r.dir,this->dir) : farPlane;

        float3 lens_du(normalize(U));
        float3 lens_dv(normalize(V));
        float3 lens_normal = cross(lens_du, lens_dv);

        float3 p = r.dir * (focalDistance / abs(dot(r.dir, lens_normal)));

        auto lens_sample = concentric_sample_disk(rng(), rng());

        float3 lens_offset = (lensRadius * lens_sample.x) * lens_du
                           + (lensRadius * lens_sample.y) * lens_dv;

        r.ori += lens_offset;
        r.dir = normalize(p - lens_offset);

        return r;
      }

      mat4 get_view_matrix() const
      {
        return view;
      }

      mat4 get_proj_matrix() const
      {
        return proj;
      }

      void init_matrices()
      {
      }
      float3 pos, dir, up;
      float fovy, aspect;
      float nearPlane, farPlane;
      float lensRadius, focalDistance;
      box2f image_region;

      float3 U, V, W;
      mat4 view, proj;
    } asPinholeCam;

    struct {
      void init(float3 pos, float3 dir, float3 up)
      {
        this->pos = pos;
        this->dir = dir;
        this->up  = up;

        float2 imgPlaneSize(1.f, 1.f);

        U = normalize(cross(dir, up)) * imgPlaneSize.x;
        V = normalize(cross(U, dir)) * imgPlaneSize.y;
        W = pos - 0.5f * U - 0.5f * V;
      }

      VSNRAY_FUNC
      inline Ray primary_ray(Ray/**/, float x, float y, float width, float height) const
      {
        float2 screen((x + 0.5f) / width, (y + 0.5f) / height);

        Ray ray;

        float theta = float(M_PI) * screen.y;
        float phi = float(2*M_PI) * screen.x;

        float3 localDir(sinf(theta) * cosf(phi),
                        cosf(theta),
                        sinf(theta) * sinf(phi));

        ray.ori = U * screen.x + V * screen.y + W;
        ray.dir = localDir * float3(1,-1,1);

        ray.tmin = 0.f;
        ray.tmax = FLT_MAX;
        return ray;
      }

      float3 dir,pos,up;
      float3 U, V, W;
    } asOmniCam;

    struct {
      void init(float3 pos, float3 dir, float3 up, float aspect, float height,
                box2f image_region)
      {
        this->pos = pos;
        this->dir = dir;
        this->up  = up;
        this->image_region = image_region;

        float2 imgPlaneSize(height * aspect, height);

        U = normalize(cross(dir, up)) * imgPlaneSize.x;
        V = normalize(cross(U, dir)) * imgPlaneSize.y;
        W = pos - 0.5f * U - 0.5f * V;
      }

      VSNRAY_FUNC
      inline Ray primary_ray(Ray/**/, float x, float y, float width, float height) const
      {
        float2 screen((x + 0.5f) / width, (y + 0.5f) / height);
        screen = (float2(1.0) - screen) * float2(image_region.min)
                               + screen * float2(image_region.max);

        Ray ray;
        ray.ori = U * screen.x + V * screen.y + W;
        ray.dir = dir;
        ray.tmin = 0.f;
        ray.tmax = FLT_MAX;
        return ray;
      }
      float3 dir,pos,up;
      float3 U, V, W;
      box2f image_region;
    } asOrthoCam;

    // Traces rays from the film through a lens system; the front of the lens is
    // at pos. In lens space, the film is at z=0, and the scene towards -z
    struct {
      void init(float3 pos, float3 dir, float3 up, box2f image_region,
                float2 filmSize, float scale, float filmDistance,
                float pupilDistance, float pupilRadius,
                const LensElement *elements, int numElements)
      {
        this->pos = pos;
        this->dir = dir;
        this->image_region = image_region;
        this->filmSize = filmSize;
        this->scale = scale;
        this->filmDistance = filmDistance;
        this->pupilDistance = pupilDistance;
        this->pupilRadius = pupilRadius;
        this->elements = elements;
        this->numElements = numElements;

        U = normalize(cross(dir, up));
        V = normalize(cross(U, dir));
      }

      // Returns false if the ray doesn't make it through the lens
      //
      // Out of line, the lens system doesn't slow down the CUDA raycaster with
      // other cameras. Not so with OWL: there, function calls are what is slow
      template <typename RNG>
      VSNRAY_FUNC
#if defined(__CUDACC__) && !defined(VSNRAY_OWL_DEVICE_CODE)
      __noinline__
#else
      inline
#endif
      bool primary_ray(Ray &ray, RNG &rng, float x, float y, float width,
                       float height) const
      {
        float2 screen((x + 0.5f) / width, (y + 0.5f) / height);
        screen = (float2(1.f) - screen) * image_region.min
                               + screen * image_region.max;

        // The image on the film is upside down
        float3 ori((0.5f - screen.x) * filmSize.x, (0.5f - screen.y) * filmSize.y, 0.f);
        auto pupil = concentric_sample_disk(rng(), rng());
        float3 d = normalize(float3(pupil.x * pupilRadius,
                                    pupil.y * pupilRadius,
                                    -pupilDistance) - ori);

        float z = -filmDistance;
        for (int i=0; i<numElements-1; ++i)
          z += elements[i].thickness;

        for (int i=numElements-1; i>=0; --i) {
          const LensElement &e = elements[i];
          if (i < numElements-1)
            z -= e.thickness;

          const bool isStop = e.curvatureRadius == 0.f;

          float t;
          float3 center(0.f, 0.f, z + e.curvatureRadius);
          if (isStop) {
            t = (z - ori.z) / d.z;
          } else {
            float3 L = ori - center;
            float b = dot(L, d);
            float disc = b * b - dot(L, L) + e.curvatureRadius * e.curvatureRadius;
            if (disc < 0.f)
              return false;
            t = e.curvatureRadius < 0.f ? -b - sqrtf(disc) : -b + sqrtf(disc);
          }

          if (t < 0.f)
            return false;

          ori += t * d;

          if (ori.x * ori.x + ori.y * ori.y > e.apertureRadius * e.apertureRadius)
            return false;

          if (isStop)
            continue;

          float3 N = normalize(ori - center);
          if (dot(N, d) > 0.f)
            N = -N;
          d = refract(-d, N, e.ior / (i > 0 ? elements[i-1].ior : 1.f));

          if (dot(d, d) < 0.5f) // total internal reflection
            return false;
        }

        ray.ori = pos + (ori.x * U + ori.y * V - (ori.z + filmDistance) * dir) * scale;
        ray.dir = normalize(d.x * U + d.y * V - d.z * dir);
        ray.tmin = 0.f;
        ray.tmax = FLT_MAX;
        return true;
      }

      float3 pos, dir;
      float3 U, V;
      box2f image_region;
      float scale; // from lens to world space

      // in lens space
      float2 filmSize;
      float filmDistance; // to the front of the lens
      float pupilDistance, pupilRadius;

      const LensElement *elements; // from front to rear
      int numElements;
    } asRealisticCam;
  };

  // Returns false if the ray is blocked by the lens
  template <typename RNG>
  VSNRAY_FUNC
  inline bool primary_ray(
      Ray &ray, RNG &rng, float x, float y, float width, float height) const
  {
    if (type == Pinhole)
      ray = asPinholeCam.primary_ray(Ray{}, rng, x, y, width, height);
    else if (type == Omni)
      ray = asOmniCam.primary_ray(Ray{}, x, y, width, height);
    else if (type == Ortho)
      ray = asOrthoCam.primary_ray(Ray{}, x, y, width, height);
    else if (type == Matrix)
      ray = asMatrixCam.primary_ray(Ray{}, x, y, width, height);
    else if (type == Realistic
        && !asRealisticCam.primary_ray(ray, rng, x, y, width, height))
      return false;

    // compute rolling shutter
    float2 screen((x + 0.5f) / width, (y + 0.5f) / height);

    float spatialFactor = 0.f;

    if (rollingShutterDirection == Left) spatialFactor = 1.f-screen.x;
    else if (rollingShutterDirection == Right) spatialFactor = screen.x;
    else if (rollingShutterDirection == Down) spatialFactor = screen.y;
    else if (rollingShutterDirection == Up) spatialFactor = 1.f-screen.y;

    float lineStartTime = shutter.min + (spatialFactor * rollingShutterDuration);

    ray.time = lineStartTime + (shutter.max - shutter.min) * rng();

    return true;
  }
};

VSNRAY_FUNC
inline Camera createCamera()
{
  Camera cam;
  memset(&cam,0,sizeof(cam));
  cam.type = Camera::Unknown;
  cam.camID = UINT_MAX;
  cam.shutter = {0.5f, 0.5f};
  return cam;
}

} // namespace visionaray::dco
