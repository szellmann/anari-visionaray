// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// visionaray
#include "visionaray/area_light.h"
#include "visionaray/bvh.h"
#include "visionaray/directional_light.h"
#include "visionaray/sampling.h"
// ours
#include "dco/common.h"
#include "dco/Surface.h"
#include "dco/sampleCDF.h"

namespace visionaray {
namespace dco {

struct LightSample
{
  float3 Le;
  float3 dir;
  float3 Nl;
  float3 f;
  float pdf;
  float dist;
};

// Light //

struct Light
{
  enum Type { Directional, Point, Quad, Spot, HDRI, Geometry, Unknown, };
  enum Side { Front, Back, Both, };

  Type type;
  unsigned lightID;
  bool visible;

  VSNRAY_FUNC
  inline bool isAreaLight() const {
    return type == Quad ||
           type == HDRI ||
           type == Geometry ||
           (type == Directional && asDirectional.angular_diameter() > 0.f) ||
           (type == Point && asPoint.radius > 0.f);
  }

  VSNRAY_FUNC
  inline float3 radiance(float3 pos, float3 dir) const {
    if (type == Directional)
      return asDirectional.intensity(pos);
    else if (type == Point)
      return asPoint.radiance(pos);
    else if (type == Quad)
      return asQuad.radiance(dir);
    else if (type == Spot)
      return asSpot.intensity(dir);
    else if (type == HDRI)
      return asHDRI.radiance(dir);
    // else if (type == Geometry)
    //   return asGeometry.radiance(dir);
    // ^^^ geometry lights have no radiance() function ^^^
    // instead, we hit the geometry associated with them w/
    // our ray and then directly evaluate the emissive component

    return {};
  }

  union {
    struct {
      directional_light<float> internal;

      VSNRAY_FUNC
      inline void set_direction(const float3 &dir)
      { internal.set_direction(dir); }

      VSNRAY_FUNC
      inline float3 direction() const
      { return internal.direction(); }

      VSNRAY_FUNC
      inline void set_cl(const float3 &cl)
      { internal.set_cl(cl); }

      VSNRAY_FUNC
      inline void set_kl(float kl)
      { internal.set_kl(kl); }

      VSNRAY_FUNC
      inline void set_angular_diameter(float ad)
      { internal.set_angular_diameter(ad); }

      VSNRAY_FUNC
      inline float angular_diameter() const
      { return internal.angular_diameter(); }

      template <typename RNG>
      VSNRAY_FUNC
      inline LightSample sample(const float3 &refPoint, RNG &rng) const
      {
        light_sample<float> ls = internal.sample(refPoint, rng);

        LightSample result;
        result.Le = intensity(refPoint);
        result.dir = ls.dir;
        result.Nl = ls.normal;
        result.pdf = ls.pdf;
        result.dist = ls.dist;
        return result;
      }

      VSNRAY_FUNC
      inline float3 intensity(const float3 &refPoint) const
      { return internal.intensity(refPoint); }

    } asDirectional;
    // point light:
    struct {
      float3 position;
      float3 color;
      float lightIntensity;
      float radius;

      template <typename RNG>
      VSNRAY_FUNC
      inline LightSample sample(const float3 &refPoint, RNG &rng) const
      {
        LightSample result;
        if (radius < FLT_MIN) {
          result.dir = position-refPoint;
          result.dist = length(result.dir);
          result.Nl = normalize(
              float3(rng() * 2.f - 1.f, rng() * 2.f - 1.f, rng() * 2.f - 1.f));
          result.pdf = 1.f;
        } else {
          float3 centerDir = position-refPoint;
          float d2 = norm2(centerDir);
          float r2 = radius*radius;

          if (d2 <= r2) {
            // case that ref-point is inside the sphere or on the boundary
            float3 Nl = uniform_sample_sphere(rng(),rng()); // sampled unit dir / normal
            float3 pos = Nl * radius + position;
            result.dir = pos-refPoint;
            result.dist = length(result.dir);
            result.pdf = 1.f / (4.f*constants::pi<float>());
          } else {
            float3 u, v;
            float3 w = normalize(centerDir);
            make_orthonormal_basis(u, v, w);

            float sintSqMax = fminf(r2/d2,1.f);
            float costMax = sqrtf(fmaxf(0.f, 1.f-sintSqMax));
            float oneMinusCostMax = sintSqMax / (1.f+costMax);

            float u1 = rng(), u2 = rng();

            // sample direction within subtended cone:
            float oneMinusCost = u1 * oneMinusCostMax;
            float cost = 1.f-oneMinusCost;
            float sint = sqrtf(fmaxf(0.f, oneMinusCost * (1.f+cost)));
            float phi  = constants::two_pi<float>() * u2;

            float3 localDir(cosf(phi) * sint, sinf(phi) * sint, cost);

            float dist = length(centerDir) * cost - sqrtf(fmaxf(0.f,r2-d2*(1-cost*cost)));
            result.dir = (localDir.x*u + localDir.y*v + localDir.z*w) * dist;
            result.dist = dist;
            float solidAngle = constants::two_pi<float>() * oneMinusCostMax;
            result.pdf = (solidAngle > 1e-12f) ? (1.f / solidAngle) : 0.f;
          }

          result.Nl = normalize(-result.dir);
        }
        result.Le = radiance(refPoint);
        return result;
      }

      VSNRAY_FUNC
      inline float3 radiance(const float3 &refPoint) const
      {
        if (radius < FLT_MIN) {
          float ld2 = norm2(refPoint-position);
          return (color * lightIntensity) / ld2;
        }

        float disc_area = constants::pi<float>() * radius * radius;
        return (color * lightIntensity) / disc_area;
      }

      VSNRAY_FUNC
      inline float pdf(const Ray &ray, const float3 hitPos) const
      {
        if (radius < FLT_MIN)
          return 0.f;

        float d2 = norm2(ray.ori - hitPos);
        float r2 = radius * radius;

        if (d2 <= r2) return 1.f / (4.f * constants::pi<float>());

        float sintSqMax = fminf(r2/d2, 1.f);
        float costMax = sqrtf(fmaxf(0.f, 1.f - sintSqMax));

        float oneMinusCostMax = sintSqMax / (1.f + costMax);
        float solidAngle = constants::two_pi<float>() * oneMinusCostMax;
        return (solidAngle > 1e-12f) ? (1.f / solidAngle) : 0.f;
      }
    } asPoint;
    // spot light:
    struct {
      float3 position;
      float3 direction;
      float cosOuterAngle;
      float cosInnerAngle;
      float3 color;
      float lightIntensity;

      template <typename RNG>
      VSNRAY_FUNC
      inline LightSample sample(const float3 &refPoint, RNG &rng) const
      {
        const float3 L = position-refPoint;

        LightSample result;
        result.Le = intensity(L) / norm2(L);
        result.dir = L;
        result.Nl = normalize(
            float3(rng() * 2.f - 1.f, rng() * 2.f - 1.f, rng() * 2.f - 1.f));
        result.pdf = 1.f;
        result.dist = length(L);
        return result;
      }

      VSNRAY_FUNC
      inline float3 intensity(const float3 lightDir) const
      {
        // compute intensity
        float spot = dot(normalize(direction), normalize(-lightDir));
        if (spot < cosOuterAngle) return float3(0.f);
        if (spot > cosInnerAngle) return color * lightIntensity;
        spot = (spot - cosOuterAngle) / (cosInnerAngle - cosOuterAngle);
        spot = spot * spot * (3.f - 2.f * spot);
        return color * lightIntensity * spot;
      }
    } asSpot;
    // quad light:
    struct {
      area_light<float,dco::Quad> internal;
      Side side;

      VSNRAY_FUNC
      inline dco::Quad &geometry()
      { return internal.geometry(); }

      VSNRAY_FUNC
      inline const dco::Quad &geometry() const
      { return internal.geometry(); }

      VSNRAY_FUNC
      inline void set_cl(const float3 &cl)
      { internal.set_cl(cl); }

      VSNRAY_FUNC
      inline void set_kl(float kl)
      { internal.set_kl(kl); }

      // Spherical rectangle of the quad as seen from refPoint (Urena et al.)
      struct SphQuad {
        float3 o, x, y, z;      // local reference system 'R'
        float z0, z0sq;
        float x0, y0, y0sq;        //
        float x1, y1, y1sq;        // rectangle coords in 'R'
        float x2, y2, y2sq;        //
        float b0, b1, b0sq, k;  // misc precomputed constants
        float S;                // solid angle of 'Q'
      };

      VSNRAY_FUNC
      inline SphQuad sphQuad(const float3 &refPoint) const
      {
        SphQuad squad;
        squad.o = refPoint;
        float exl = length(geometry().e1), eyl = length(geometry().e2);
        // compute local reference system 'R'
        squad.x = geometry().e1 / exl;
        squad.y = geometry().e2 / eyl;
        squad.z = cross(squad.x, squad.y);
        // compute rectangle coords in local reference system
        float3 d = geometry().v1 - refPoint;
        squad.z0 = dot(d, squad.z);
        // flip 'z' to make it point against 'Q'
        if (squad.z0 > 0) {
          squad.z  *= -1.f;
          squad.z0 *= -1.f;
        }
        squad.z0sq = squad.z0 * squad.z0;
        squad.x0 = dot(d, squad.x);
        squad.y0 = dot(d, squad.y);
        squad.x1 = squad.x0 + exl;
        squad.y1 = squad.y0 + eyl;
        squad.y0sq = squad.y0 * squad.y0;
        squad.y1sq = squad.y1 * squad.y1;
        // create vectors to four vertices
        float3 v00(squad.x0, squad.y0, squad.z0);
        float3 v01(squad.x0, squad.y1, squad.z0);
        float3 v10(squad.x1, squad.y0, squad.z0);
        float3 v11(squad.x1, squad.y1, squad.z0);
        // compute normals to edges
        float3 n0 = normalize(cross(v00, v10));
        float3 n1 = normalize(cross(v10, v11));
        float3 n2 = normalize(cross(v11, v01));
        float3 n3 = normalize(cross(v01, v00));
        // compute internal angles (gamma_i)
        float g0 = acosf(-dot(n0,n1));
        float g1 = acosf(-dot(n1,n2));
        float g2 = acosf(-dot(n2,n3));
        float g3 = acosf(-dot(n3,n0));
        // compute predefined constants
        squad.b0 = n0.z;
        squad.b1 = n2.z;
        squad.b0sq = squad.b0 * squad.b0;
        squad.k = constants::two_pi<float>() - g2 - g3;
        // compute solid angle from internal angles
        squad.S = g0 + g1 - squad.k;
        return squad;
      }

      template<typename RNG>
      VSNRAY_FUNC
      inline LightSample sample(const float3 &refPoint, RNG &rng) const
      {
        // Quad light sampling technique by Urena et al. (2013)
        // An Area-Preserving Parametrization for Spherical Rectangles

        LightSample ls{};

        SphQuad squad = sphQuad(refPoint);

        if (squad.S == 0.f) {
          // projected area is 0
          ls.pdf = 0.f;
          return ls;
        }

        // --- sampling ---------------

        float u = rng(), v = rng();
        float eps = 1e-10f;

        // 1. compute 'cu'
        float au = u * squad.S + squad.k;
        float fu = (cosf(au) * squad.b0 - squad.b1) / sinf(au);
        float cu = 1/sqrtf(fu*fu + squad.b0sq) * (fu>0 ? +1 : -1);
              cu = clamp(cu, -1.f, 1.f); // avoid NaNs
        // 2. compute 'xu'
        float xu = -(cu * squad.z0) / sqrtf(1 - cu*cu);
              xu = clamp(xu, squad.x0, squad.x1); // avoid Infs
        // 3. compute 'yv'
        float d  = sqrtf(xu*xu + squad.z0sq);
        float h0 = squad.y0 / sqrtf(d*d + squad.y0sq);
        float h1 = squad.y1 / sqrtf(d*d + squad.y1sq);
        float hv = h0 + v * (h1-h0), hv2 = hv*hv;
        float yv = (hv2 < 1-eps) ? (hv*d)/sqrtf(1-hv2) : squad.y1;
        // 4. transform (xu,yv,z0) to world coors
        float3 p(squad.o + xu*squad.x + yv*squad.y + squad.z0*squad.z);

        // Satisfy get_normal() interface
        struct { float3 isect_pos; } hr;
        hr.isect_pos = p;

        ls.dir = p - refPoint;
        ls.dist = length(ls.dir);
        ls.Le = radiance(ls.dir);
        ls.Nl = get_normal(hr, geometry());
        ls.pdf = 1.f/squad.S;

        return ls;
      }

      VSNRAY_FUNC
      inline float3 radiance(const float3 &lightDir) const
      { return internal.intensity(lightDir) / area(geometry()); }

      // The density sample() picks a direction with: uniform over the solid
      // angle the quad subtends from the ray origin
      VSNRAY_FUNC
      inline float pdf(const Ray &ray, const float3 hitPos) const
      {
        const float S = sphQuad(ray.ori).S;
        return S > 0.f ? 1.f/S : 0.f;
      }

    } asQuad;
    // HDRI:
    struct {
#ifdef WITH_CUDA
      cuda_texture_ref<float4, 2> radianceTexture;
#elif defined(WITH_HIP)
      hip_texture_ref<float4, 2> radianceTexture;
#else
      texture_ref<float4, 2> radianceTexture;
#endif
      float scale;
      mat3 toWorld;
      mat3 toLocal;
      struct CDF {
        float *rows;
        float *lastCol;
        unsigned width;
        unsigned height;
      } cdf;

      template <typename RNG>
      VSNRAY_FUNC
      inline LightSample sample(const float3 &refPoint, RNG &rng) const
      {
        CDFSample sample = sampleCDF(cdf.rows, cdf.lastCol, cdf.width, cdf.height, rng(), rng());
        float3 dir = toPolar(sample.uv);
        float3 L = toWorld*dir;
        LightSample ls;
        ls.Le  = radiance(L);
        ls.dir = L;
        ls.Nl = -L;
        ls.pdf = sample.pdf*invJacobian(dir);
        ls.dist = FLT_MAX;
        return ls;
      }

      VSNRAY_FUNC
      inline float3 radiance(const float3 dir) const
      {
        return tex2D(radianceTexture, toUV(toLocal*dir)).xyz()*scale;
      }

      VSNRAY_FUNC
      inline float pdf(const Ray &ray, const float3 hitPos) const
      {
        float3 dir = toLocal*ray.dir;
        return pdfCDF(cdf.rows, cdf.lastCol, cdf.width, cdf.height, toUV(dir))
            * invJacobian(dir);
      }

      // Converts densities w.r.t. uv to solid angle
      VSNRAY_FUNC
      inline float invJacobian(const float3 localDir) const
      {
        float sinTheta = sqrtf(fmaxf(1.f - localDir.y*localDir.y, 1e-12f));
        return 1.f / (2.f * constants::pi<float>() * constants::pi<float>() * sinTheta);
      }

    } asHDRI;
    struct {
      unsigned geomID;
      unsigned matID;
      float surfaceArea;

    } asGeometry;
  };
};

VSNRAY_FUNC
inline Light xfmLight(const Light &light, const mat4 &xfm)
{
  Light result = light;
  if (light.type == Light::Point) {
    float4 pos(light.asPoint.position,1.f);
    pos = xfm * pos;
    result.asPoint.position = pos.xyz();
  } else if (light.type == Light::Directional) {
    float3 dir = light.asDirectional.direction();
    mat3 LU = top_left(xfm);
    result.asDirectional.set_direction(LU * dir);
  } else if (light.type == Light::Spot) {
    float4 pos(light.asSpot.position, 1.f);
    float3 dir = light.asSpot.direction;
    pos = xfm * pos;
    mat3 LU = top_left(xfm);
    result.asSpot.position = pos.xyz();
    result.asSpot.direction = LU * dir;
  } else if (light.type == Light::Quad) {
    float4 v1(light.asQuad.geometry().v1, 1.f);
    float3 e1 = light.asQuad.geometry().e1;
    float3 e2 = light.asQuad.geometry().e2;
    v1 = xfm * v1;
    mat3 LU = top_left(xfm);
    e1 = LU * e1;
    e2 = LU * e2;
    result.asQuad.geometry().v1 = v1.xyz();
    result.asQuad.geometry().e1 = e1;
    result.asQuad.geometry().e2 = e2;
  } else {
    // TODO!
  }
  return result;
}

VSNRAY_FUNC
inline Light createLight()
{
  Light light;
  memset(&light,0,sizeof(light));
  light.type = Light::Unknown;
  light.lightID = UINT_MAX;
  light.visible = true;
  return light;
}

// LightRef associates a light with an instance
struct LightRef
{
  unsigned lightID;
  unsigned instID;
  unsigned nodeID; // leaf in the light BVH, or ~0u
};

// Light with distance falloff, to build a BVH over them
struct LightPrim
{
  aabb bounds;
  float3 intensity;
  unsigned lightID; // index into allLights
  mat3 orientation; // mean of n*transpose(n) over the surface
  bool isSpot;
};

VSNRAY_FUNC
inline aabb get_bounds(const LightPrim &prim)
{
  return prim.bounds;
}

inline void split_primitive(
    aabb &L, aabb &R, float plane, int axis, const LightPrim &prim)
{
  assert(0);
}

// The lights below a node of the light BVH, taken together
struct LightCluster
{
  float3 position; // center, weighted by intensity
  float variance; // mean squared distance to the center, weighted by intensity
  float3 intensity;
  unsigned parent; // node ID; not valid for the root
  unsigned next; // node ID to continue at behind the subtree; 0 at the end
  bool hasSpot; // the intensity also depends on the direction

  // Relative intensity towards w is sqrt(dot(w,falloff*w)); that's exact for
  // flat surfaces, spheres, and points
  mat3 falloff;
};

// Accelerator to pick lights by importance //

struct LightAccel
{
  typedef bvh_ref_t<LightPrim, bvh_node> BVH;

  BVH bvh; // over the lights with distance falloff
  LightCluster *clusters; // one per node of the BVH

  // the lights at infinity, as indices into allLights
  unsigned *infiniteLights;
  unsigned numInfiniteLights;

  VSNRAY_FUNC
  inline bool isValid() const
  {
    return bvh.num_nodes() > 0 && clusters;
  }
};

// The lights to shade the surfaces with that are visible in a screen tile
struct LightTile
{
  enum { Size = 16, MaxLights = 1023 };
  enum : unsigned { NodeBit = 0x80000000u };

  aabb bounds; // the lights are for positions in here; invalid if too many
  unsigned numLights;
  unsigned lights[MaxLights]; // index into allLights, or light BVH node | NodeBit

  // Number of tiles in a frame
  VSNRAY_FUNC
  inline static uint2 count(uint2 size)
  {
    return uint2((size.x+Size-1)/Size, (size.y+Size-1)/Size);
  }
};

VSNRAY_FUNC
inline LightAccel createLightAccel()
{
  LightAccel accel;
  memset(&accel,0,sizeof(accel));
  return accel;
}

} // namespace visionaray::dco

inline VSNRAY_FUNC int uniformSampleOneLight(Random &rnd, int numLights)
{
  int which = int(rnd() * numLights); if (which == numLights) which = 0;
  return which;
}

} // namespace visionaray
