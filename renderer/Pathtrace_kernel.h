// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "renderer/common.h"

namespace visionaray {

enum RayType { Radiance, Shadow, AO, Miss, None, };

VSNRAY_FUNC
inline float safe_rcp(float f)
{ return f > 0.f ? 1.f/f : 0.f; }

// Pixels that a world position (or, for the background, a direction) moved
// since the last frame
VSNRAY_FUNC
inline float4 motionVector(const ScreenSample &ss,
                           const RendererState &rendererState,
                           const float3 &posOrDir,
                           bool isDir = false)
{
  recti viewport{0,0,(int)ss.frameSize.x,(int)ss.frameSize.y};
  mat4 prevMV = rendererState.prevMV, currMV = rendererState.currMV;
  if (isDir) // infinitely far away, so the camera's position doesn't matter
    prevMV.col3 = currMV.col3 = float4(0.f,0.f,0.f,1.f);

  vec3 prevWP, currWP;
  project(prevWP, posOrDir, prevMV, rendererState.prevPR, viewport);
  project(currWP, posOrDir, currMV, rendererState.currPR, viewport);
  return float4(prevWP.xy() - currWP.xy(), 0.f, 1.f);
}

struct ShadeState
{
  float3 baseColor{0.f};
  float3 shadedColor{0.f};
  float3 emission{0.f};
  float3 hitPos{0.f};
  float3 gn{0.f}, sn{0.f}, ln{0.f};
  int aoSamples{0};
  float aoWeights{0.f};
  float aoCount{0.f};
  BSDFSample bsdfSample{};
  LightSample lightSample{};
  float misWeightBSDF{1.f};
  float misWeightNEE{0.f};
  bool shadowPassesGlass{false}; // shadow ray ignores transmissive surfaces
  bool scattered{false}; // path had a vertex that wasn't transmissive
  struct {
    RayType rayType{None};
    Ray ray;
  } next;
  struct {
    float light{1.f};
    float ao{1.f};
  } visibility;
};

template<RayType Type>
VSNRAY_FUNC inline void prepareNextRay(ShadeState &shadeState,
                                       ScreenSample &ss,
                                       const Ray &ray,
                                       const RendererState &rendererState,
                                       const dco::World &world)
{
  auto &hitPos = shadeState.hitPos;
  auto &gn = shadeState.gn;
  auto &sn = shadeState.sn;
  auto &ln = shadeState.ln;
  auto &bsdfSample = shadeState.bsdfSample;
  auto &lightSample = shadeState.lightSample;
  auto &next = shadeState.next;

  next.rayType = Type;
  const float eps = epsilonFrom(hitPos, ray.dir, length(ray.ori-hitPos));
  // continue on the other side of the surface if the ray passes through:
  float side = 1.f;
  if constexpr (Type != AO) {
    const float3 dir = Type == Shadow ? lightSample.dir : bsdfSample.dir;
    if (bsdfSample.isTransmissive && dot(sn,dir) < 0.f) side = -1.f;
  }
  next.ray.ori = hitPos + gn * (side * eps);

  if constexpr (Type == Shadow) {
    float3 lightDir = lightSample.dir;
    float d = lightSample.dist;

    if (d < FLT_MAX) { // not a directional light
      // calculate safe distance to avoid self-intersection
      float3 Nl = ln;
      // orient light normal towards shadow ray origin
      if (dot(Nl,-lightSample.dir) < 0.f) Nl = -Nl;

      float3 lightPos = hitPos+lightSample.dir;
      const float epsl = epsilonFrom(hitPos, -lightSample.dir, length(lightPos));
      float3 offsetLightPos = lightPos + Nl * epsl;

      lightDir = offsetLightPos-next.ray.ori;
      d = length(lightDir);
    }

    Ray &shadowRay = next.ray;
    shadowRay.dir = normalize(lightDir);
    shadowRay.tmin = 0.f;
    shadowRay.tmax = d;
    shadowRay.time = ray.time;
    shadowRay.dbg = ray.dbg;
    next.rayType = Shadow;
  }
  else if constexpr (Type == AO) {
    vec3 u, v, w = sn;
    make_orthonormal_basis(u,v,w);
    auto sp = cosine_sample_hemisphere(ss.random(), ss.random());
    vec3 dir = normalize(sp.x*u + sp.y*v + sp.z*w);

    Ray &aoRay = next.ray;
    aoRay.dir = dir;
    aoRay.tmin = 0.f;
    aoRay.tmax = rendererState.occlusionDistance;
    aoRay.time = ray.time;
    aoRay.dbg = ray.dbg;
    next.rayType = AO;
  }
  else if constexpr (Type == Radiance) {
    Ray &bsdfRay = next.ray;
    bsdfRay.dir = normalize(bsdfSample.dir);
    bsdfRay.tmin = 0.f;
    bsdfRay.tmax = 1e31f;
    bsdfRay.time = ray.time;
    bsdfRay.dbg = ray.dbg;
    next.rayType = Radiance;
  }
}

VSNRAY_FUNC
#if defined(__CUDACC__) || (defined(FAKE_OWL_DEVICE_IR) && defined(__wasm32__))
static __noinline__
#else
inline
#endif
void shade(ScreenSample &ss, const Ray &ray, RayType rayType, unsigned worldID,
    const DeviceObjectRegistry &onDevice, const RendererState &rendererState,
    const HitRec &hitRec,
    ShadeState &shadeState,
    PixelSample &result,
    unsigned bounceID,
    float3 &transmittance)
{
  auto &baseColor = shadeState.baseColor;
  auto &shadedColor = shadeState.shadedColor;
  auto &emission = shadeState.emission;
  auto &hitPos = shadeState.hitPos;
  auto &gn = shadeState.gn;
  auto &sn = shadeState.sn;
  auto &ln = shadeState.ln;
  auto &aoSamples = shadeState.aoSamples;
  auto &aoWeights = shadeState.aoWeights;
  auto &aoCount = shadeState.aoCount;
  auto &bsdfSample = shadeState.bsdfSample;
  auto &lightSample = shadeState.lightSample;
  auto &misWeightBSDF = shadeState.misWeightBSDF ;
  auto &misWeightNEE = shadeState.misWeightNEE ;
  auto &next = shadeState.next;
  auto &visibility = shadeState.visibility;

  next.rayType = Miss;

  const dco::World &world = onDevice.worlds[worldID];
  const bool useLightBVH = rendererState.useLightBVH && world.lightAccel.clusters;

  if (rayType == Radiance) {

    baseColor = float3{0.f};
    shadedColor = float3{0.f};
    emission = float3{0.f};
    visibility.light = 1.f;
    visibility.ao = 1.f;
    shadeState.shadowPassesGlass = false;
    aoSamples = 0;
    aoWeights = 0.f;
    aoCount = 0.f;

    if (!hitRec.hit()) {
      next.rayType = Miss;
      return;
    }

    hitPos = ray.ori + hitRec.t * ray.dir;

    if (hitRec.type == HitRec::Light) {
      const dco::Light &light = getLight(world.allLights, hitRec.objID, onDevice);
      emission = light.radiance(hitPos,ray.dir);
      misWeightNEE = 1.f;

      if (bounceID == 0) {
        result.motionVec = light.type == dco::Light::HDRI
            ? motionVector(ss, rendererState, ray.dir, true)
            : motionVector(ss, rendererState, hitPos);
      }

      // Multiply by MIS weight:
      if (bounceID > 0) {
        float lightPDF = 0.f;
        if (light.type == dco::Light::Quad) {
          lightPDF = light.asQuad.pdf(ray,hitPos);
        } else if (light.type == dco::Light::HDRI) {
          lightPDF = light.asHDRI.pdf(ray,hitPos);
        } else if (light.type == dco::Light::Point) {
          lightPDF = light.asPoint.pdf(ray,hitPos);
        }

        lightPDF *= pickLightPDF(world, useLightBVH, hitRec.objID, ray.ori);
        misWeightBSDF = power_heuristic(bsdfSample.pdf,lightPDF);
      }

      next.rayType = Miss;
      return;
    }

    const dco::Instance &inst = onDevice.instances[hitRec.instID];
    const dco::Group &group = onDevice.groups[inst.groupID];
    // volumes have a material, too:
    const dco::Material &mat = onDevice.materials[group.materials[hitRec.objID]];

    dco::AttributeRec attribs = {};
    MaterialValues mv;

    float3 color{1.f};
    float transmission{0.f};
    float3 gn_unflipped{0.f};
    float3 tng{0.f}, btng{0.f};
    float3 viewDir = -normalize(ray.dir);

    if (hitRec.type == HitRec::Volume) {
      const dco::Volume &vol = onDevice.volumes[group.volumes[hitRec.objID]];

      if (vol.gradientShading) {
        float3 P = vol.field.pointToVoxelSpace(hitRec.localHitPos);
        float3 delta(vol.field.cellSize, vol.field.cellSize, vol.field.cellSize);
        delta *= float3(vol.field.voxelSpaceTransform(0,0),
                        vol.field.voxelSpaceTransform(1,1),
                        vol.field.voxelSpaceTransform(2,2));
        if (sampleGradient(vol.field,P,delta,gn))
          gn = normalize(gn);
      }

      // TODO: this overwrites the (gradient shading) normal?!
      if (rendererState.ambientSamples > 0 && length(gn) < 1e-3f)
        gn = uniform_sample_sphere(ss.random(), ss.random());

      gn_unflipped = gn;

      sn = gn;

      mat3 nxfm = getNormalTransform(inst, ray);
      gn = nxfm * gn;
      sn = nxfm * sn;

      if (dot(gn,viewDir) < 0.f) gn = -gn;
      if (dot(sn,viewDir) < 0.f) sn = -sn;

      mv = getMaterialValues(
          mat, onDevice, attribs, hitRec.localHitPos, hitRec.primID);

      color = hitRec.asVolume.albedo;
    } else {
      const dco::Geometry &geom = onDevice.geometries[group.geoms[hitRec.objID]];

      float2 uv{hitRec.asSurface.u,hitRec.asSurface.v};
      getNormals(geom, hitRec.primID, hitRec.localHitPos, uv, gn, sn);

      float3 worldNormal = gn;

      mat3 nxfm = getNormalTransform(inst, ray);
      gn = normalize(nxfm * gn);
      sn = normalize(nxfm * sn);

      gn_unflipped = gn;

      if (dot(gn,viewDir) < 0.f) gn = -gn;
      if (dot(sn,viewDir) < 0.f) sn = -sn;

      attribs = getAttributes(geom,
                              &inst,
                              hitPos,
                              worldNormal,
                              hitRec.localHitPos,
                              gn,
                              hitRec.primID,
                              uv);

      mv = getMaterialValues(
          mat, onDevice, attribs, hitRec.localHitPos, hitRec.primID);

      color = getColor(mv);

      transmission = mv.transmission * (1.f-mv.metallic);

      // Hit from the inside? Then the ray traveled through the medium:
      if (transmission > 0.f && dot(gn_unflipped,viewDir) < 0.f) {
        const float dist = (hitRec.t - ray.tmin) * length(ray.dir);
        transmittance *= beerLambert(getAbsorption(mat) * dist);
      }

      float4 tangent = getTangent(geom, hitRec.primID, hitRec.localHitPos, uv);
      if (length(sn) > 0.f && length(tangent.xyz()) > 0.f) {
        tng = top_left(getTransform(inst, ray)) * tangent.xyz();
        tng = normalize(tng - sn * dot(sn, tng));
        btng = cross(sn, tng) * tangent.w;
        sn = getPerturbedNormal(
            mat, onDevice, attribs, hitRec.localHitPos, hitRec.primID, tng, btng, sn);
      }

      emission = getEmission(mat, onDevice, attribs, hitRec.localHitPos, hitRec.primID);
      if (bounceID > 0 && rgb_to_luminance(emission) > FLT_MIN) {
        float A_prim = 0.f;
        if (geom.type == dco::Geometry::Triangle) {
          auto triangle = geom.as<dco::Triangle>(hitRec.primID);
          const mat4 &xfm = inst.xfms[0];
          float3 v1 = (xfm * float4(triangle.v1, 1.f)).xyz();
          float3 v2 = (xfm * float4(triangle.v1 + triangle.e1, 1.f)).xyz();
          float3 v3 = (xfm * float4(triangle.v1 + triangle.e2, 1.f)).xyz();
          A_prim = area(dco::Triangle(v1, v2 - v1, v3 - v1));
        } else if (geom.type == dco::Geometry::Sphere) {
          auto sphere = geom.as<dco::Sphere>(hitRec.primID);
          // TODO: transform? And if so, how do we handle non-uniform scale?
          A_prim = area(sphere);
        }

        float ld = length(hitPos-ray.ori);
        float3 L = normalize(hitPos-ray.ori);
        float LdotNl = dot(-L,gn);
        if (LdotNl < 0.f) {
          L = -L;
          LdotNl = -LdotNl;
        }

        float areaPDF = A_prim > 0.f ? 1.f / (geom.primitives.len * A_prim) : 0.f;
        //float lightPDF = LdotNl > 1e-12f ? areaPDF * (ld * ld) / LdotNl : 0.f;
        float lightPDF = areaPDF * (ld * ld) / LdotNl;

        const unsigned geomLight = group.geomLights[hitRec.objID];
        if (dco::validHandle(geomLight)) {
          lightPDF *= pickLightPDF(
              world, useLightBVH, world.instLights[hitRec.instID] + geomLight,
              ray.ori);
          misWeightBSDF = power_heuristic(bsdfSample.pdf,lightPDF);
        } else {
          misWeightBSDF = 1.f; // not sampled as a light
        }
      }
    }

    if (bounceID==0) {
      result.depth = hitRec.t;
      result.primId = hitRec.primID;
      result.objId = group.objIds[hitRec.objID];
      result.instId = inst.userID;
      result.Ng = gn;
      result.Ns = sn;
      result.albedo = color;

      // Assume for now the hit was diffuse!
      result.motionVec = motionVector(ss, rendererState, hitPos);
    }

    float pickPDF;
    const unsigned lightID = pickLight(world, useLightBVH, hitPos, ss.random, pickPDF);

    if (dco::validHandle(lightID)) {
      const dco::LightRef &lightRef = world.allLights[lightID];
      lightSample = sampleLight(onDevice, lightRef, hitPos, ss.random);
      ln = lightSample.Nl;
    }

    if (rendererState.renderMode == RenderMode::Default) {
      vec3 lightDir = normalize(lightSample.dir);
      float NdotL = length(sn) > 1e-4f ? fmaxf(0.f,dot(sn,lightDir)) : 1.f;
      if (transmission > 0.f) NdotL = fabsf(dot(sn,lightDir));

      float bsdfPDF = 0.f;

      const float lightPDF = lightSample.pdf * pickPDF;

      if (hitRec.type == HitRec::Volume)
        shadedColor = hitRec.asVolume.albedo;
      else
        shadedColor = float3(1,1,1);

      if (mv.type != dco::Material::Unknown) {
        lightSample.f = evalMaterial(mv,
                                     gn, sn,
                                     gn_unflipped,
                                     tng, btng,
                                     viewDir,
                                     lightDir,
                                     &bsdfPDF);
        shadedColor *= lightSample.f;
      }
      shadedColor *= lightSample.Le * NdotL * safe_rcp(lightPDF);

      if (hitRec.type == HitRec::Volume) {
        // isotropic phase function
        bsdfSample.dir = uniform_sample_sphere(ss.random(), ss.random());
        bsdfSample.f = hitRec.asVolume.albedo * float3(1.f);//over 4 PI (cancels)
        bsdfSample.pdf = 1.f;//over 4 PI (cancels)
        bsdfSample.cosT = 1.f;
        bsdfSample.isSpecular = false;
        bsdfSample.isTransmissive = false;
      } else {
        bsdfSample = sampleMaterial(mv,
                                    gn, sn,
                                    gn_unflipped,
                                    tng, btng,
                                    viewDir, ss.random);
      }

      misWeightNEE = 0.f;
      if (dco::validHandle(lightID) && lightPDF > 0.f) {
        const dco::Light &light = getLight(world.allLights, lightID, onDevice);
        if (light.isAreaLight()) {
          // lightPDF already includes picking the light; the BSDF sample
          // that would hit it doesn't pick lights
          misWeightNEE = power_heuristic(lightPDF,bsdfPDF);
        }
        else {
          // sampled a delta light source:
          misWeightNEE = 1.f;

          // Bounces can't hit these, so their light reaches surfaces behind
          // glass through the shadow rays. Don't count it a second time when
          // the path gets to the glass:
          if (transmission <= 0.f)
            shadeState.shadowPassesGlass = true;
          else if (shadeState.scattered && dot(sn,lightDir) < 0.f)
            misWeightNEE = 0.f;
        }
      }
      if (transmission <= 0.f) shadeState.scattered = true;
    }
    else if (rendererState.renderMode == RenderMode::PrimitiveId)
      shadedColor = randomColor(result.primId).xyz();
    else if (rendererState.renderMode == RenderMode::WorldPosition)
      shadedColor = attribs.worldPos;
    else if (rendererState.renderMode == RenderMode::ObjectPosition)
      shadedColor = attribs.objectPos;
    else if (rendererState.renderMode == RenderMode::Ng)
      shadedColor = (gn + float3(1.f)) * float3(0.5f);
    else if (rendererState.renderMode == RenderMode::Ns)
      shadedColor = (sn + float3(1.f)) * float3(0.5f);
    else if (rendererState.renderMode == RenderMode::Tangent)
      shadedColor = (tng + float3(1.f)) * float3(0.5f);
    else if (rendererState.renderMode == RenderMode::Bitangent)
      shadedColor = (btng + float3(1.f)) * float3(0.5f);
    else if (rendererState.renderMode == RenderMode::Albedo)
      shadedColor = color;
    else if (rendererState.renderMode == RenderMode::MotionVec) {
      vec2 xy = result.motionVec.xy();
      float x = xy.x, y = xy.y;
      vec2 plr = length(xy) < 1e-10f ? vec2(0.f) : vec2(sqrt(x * x + y * y),atan(y / x));
      float angle = 180+plr.y * visionaray::constants::radians_to_degrees<float>();
      float mag = plr.x;
      vec3 hsv(angle,1.f,mag);
      shadedColor = hsv2rgb(hsv);
    } else if (rendererState.renderMode == RenderMode::GeometryAttribute0)
      shadedColor = getAttribute(attribs, dco::Attribute::_0).xyz();
    else if (rendererState.renderMode == RenderMode::GeometryAttribute1)
      shadedColor = getAttribute(attribs, dco::Attribute::_1).xyz();
    else if (rendererState.renderMode == RenderMode::GeometryAttribute2)
      shadedColor = getAttribute(attribs, dco::Attribute::_2).xyz();
    else if (rendererState.renderMode == RenderMode::GeometryAttribute3)
      shadedColor = getAttribute(attribs, dco::Attribute::_3).xyz();
    else if (rendererState.renderMode == RenderMode::GeometryColor)
      shadedColor = getAttribute(attribs, dco::Attribute::Color).xyz();

    if (rendererState.renderMode == RenderMode::Default)
      baseColor = color * (1.f-transmission); // for ambient light
    else
      baseColor = shadedColor;
  }

  // Advance state machine:
  if (rayType == Radiance) {
    // Is there a light? test if we're in shadow:
    if (lightSample.pdf >= 0) {
      prepareNextRay<Shadow>(shadeState,ss,ray,rendererState,world);
      return;
    }

    // No light? test for AO:
    if (aoSamples < rendererState.ambientSamples) {
      prepareNextRay<AO>(shadeState,ss,ray,rendererState,world);
      return;
    }

    // Visibility accounted for? Try doing a bounce:
    if (bsdfSample.pdf >= 0.f) {
      prepareNextRay<Radiance>(shadeState,ss,ray,rendererState,world);
      return;
    }
    return;
  } else if (rayType == Shadow) {
    // Shadow ray? Finalize light visibility term:
    int surfV = hitRec.type==HitRec::Surface ? 0 : 1;
    float volTr = hitRec.type==HitRec::Volume ? 0.f : 1.f;

    visibility.light = surfV * volTr;

    // Test AO after shadow rays:
    if (aoSamples < rendererState.ambientSamples) {
      prepareNextRay<AO>(shadeState,ss,ray,rendererState,world);
      return;
    }

    // Visibility accounted for? Try doing a bounce:
    if (bsdfSample.pdf >= 0.f) {
      prepareNextRay<Radiance>(shadeState,ss,ray,rendererState,world);
      return;
    }
    return;
  } else if (rayType == AO) {
    aoSamples++;

    float weight = fmaxf(0.f, dot(ray.dir,sn));
    aoWeights += weight;
    if (weight > 0.f && hitRec.hit()) {
      aoCount += weight;
    }

    // Tested for AO? Check if there are samples left:
    if (aoSamples < rendererState.ambientSamples) {
      prepareNextRay<AO>(shadeState,ss,ray,rendererState,world);
      return;
    }

    // No more samples to compute? Finalize AO visibility term:
    float aoV = 0.f;
    if (aoWeights > 0.f) {
      aoV = 1.f - (aoCount/aoWeights);
    }
    visibility.ao *= aoV;

    // Visibility accounted for? Try doing a bounce:
    if (bsdfSample.pdf >= 0.f) {
      prepareNextRay<Radiance>(shadeState,ss,ray,rendererState,world);
      return;
    }
    return;
  }
}


// Renders pixel (x,y); called once per pixel, from the renderer's
// for_each loop or from an OptiX raygen program
VSNRAY_FUNC
inline void renderPixelPathtrace(int x, int y,
                                 uint2 size,
                                 unsigned worldID,
                                 int frameID,
                                 const DeviceObjectRegistry &onDevice,
                                 const RendererState &rendererState,
                                 const dco::Frame &frame,
                                 const dco::Camera &cam)
{
  int pixelID = x + size.x * y;
  // accumID restarts when the camera moves, but TAA needs new samples each frame
  Random rng(pixelID, rendererState.taaEnabled ? frameID : rendererState.accumID);
  ScreenSample ss{x, y, frameID, size, rng};
  Ray ray;
  uint64_t clock_begin = cycleCounter();

  float4 accumColor{0.f};
  PixelSample closestSample = {};
  closestSample.depth = 1e31f;
  closestSample.motionVec = float4(0,0,0,1);
  int spp = rendererState.pixelSamples;

  for (int sampleID=0; sampleID<spp; ++sampleID) {

    // jitter pixel sample
    float xf(x), yf(y);
    vec2f jitter(ss.random() - .5f, ss.random() - .5f);
    xf += jitter.x;
    yf += jitter.y;

    ray = cam.primary_ray(ss.random, xf, yf, float(size.x), float(size.y));

    // opaque black where the casing of the realistic camera's lens is in the way
    if (ray.dir == float3(0.f)) {
      accumColor.w += 1.f;
      continue;
    }

#if 1
    ray.dbg = ss.debug();
#endif

    // if (ss.debug()) printf("Rendering frame ==== %u\n", rendererState.accumID);

    PixelSample ps;
    if (rendererState.bgImage.width())
      ps.color = tex2D(rendererState.bgImage,float2(xf/size.x,yf/size.y));
    else
      ps.color = rendererState.bgColor;
    ps.depth = 1e31f;
    ps.albedo = float3(0.f);
    ps.motionVec = float4(0,0,0,1);

    if (onDevice.TLSs[worldID].num_primitives() != 0) {

      HitRec firstHit;
      ShadeState shadeState;
      RayType rayType = Radiance;
      float3 throughput{1.f};
      float3 intensity{0.f};
      float alpha{1.f};
      bool seeThrough{true}; // only transmissive surfaces so far
      // The first two semi-transparent surfaces that are directly visible get
      // blended: when the path from there ends, a new one starts behind them
      const Ray primaryRay = ray;
      PixelSample layer = ps;
      int numBlended{0};
      float weightBehind{0.f}, tBehind{0.f};
      for (unsigned passID=0, bounceID=0;true;++passID) {
        ray = clipRay(ray, rendererState.clipPlanes, rendererState.numClipPlanes);
        bool shadow = rayType == Shadow || rayType == AO;
        float3 transmittance{1.f};
        HitRec hitRec = intersectAll(ray, worldID, onDevice, rng, bounceID, shadow,
            rayType == Shadow && shadeState.shadowPassesGlass, transmittance,
            rayType == Radiance && bounceID == 0 && numBlended < 2);

        if (rayType == Radiance && bounceID == 0
            && hitRec.type == HitRec::Surface && hitRec.asSurface.opacity < 1.f) {
          weightBehind = throughput.x * (1.f-hitRec.asSurface.opacity);
          tBehind = hitRec.t + epsilonFrom(
              ray.ori + hitRec.t * ray.dir, ray.dir, hitRec.t);
          throughput *= hitRec.asSurface.opacity;
          numBlended++;
        }

        // The background is visible through transmissive and blended surfaces:
        if (rayType == Radiance && passID > 0 && seeThrough && !hitRec.hit()) {
          intensity += throughput * ps.color.xyz();
          alpha -= rgb_to_luminance(throughput) * (1.f-ps.color.w);
        }

        // 1. radiance
        // 2. shadow (optional)
        // 3. AO (optional)
        shade(ss, ray, rayType, worldID, onDevice,
              rendererState,
              hitRec,
              shadeState,
              layer, bounceID, transmittance);

        if (rayType == Radiance && bounceID == 0) {
          // Blend albedo like color, the rest is from the closest surface
          const float3 albedo = (passID > 0 ? ps.albedo : float3(0.f))
              + throughput * layer.albedo;
          if (passID == 0) ps = layer;
          ps.albedo = albedo;
        }

        if (rayType == Shadow)
          shadeState.shadedColor *= transmittance;
        else if (rayType == Radiance)
          throughput *= transmittance;

        if (passID == 0 && bounceID == 0) {
          firstHit = hitRec;
        }

        ray = shadeState.next.ray;
        rayType = shadeState.next.rayType;

        // The path has to enter through the first surface; mirror reflections
        // don't show the background
        if (rayType == Radiance) {
          seeThrough = seeThrough && shadeState.bsdfSample.isTransmissive
              && (bounceID > 0 || dot(shadeState.sn,ray.dir) < 0.f);
        }

        if (rayType == Miss || rayType == Radiance) {
          float3 direct = (shadeState.shadedColor * shadeState.visibility.light);
          float3 ambient= (shadeState.baseColor * rendererState.ambientColor
                  * rendererState.ambientRadiance * shadeState.visibility.ao);
          float3 contribution = throughput * (shadeState.misWeightNEE * direct
              + shadeState.misWeightBSDF * shadeState.emission + ambient);
          // largest luminance of one contribution to the path
          const float maxLum = rendererState.fireflyClampThreshold;
          const float lum = rgb_to_luminance(contribution);
          if (maxLum > 0.f && lum > maxLum)
            contribution *= maxLum / lum;
          intensity += contribution;
          throughput *= shadeState.bsdfSample.f
              * shadeState.bsdfSample.cosT * safe_rcp(shadeState.bsdfSample.pdf);
          bounceID++;
        }

        float tpmax = max_element(throughput);

        bool done = rayType == Miss || bounceID > rendererState.maxBounce ||
                    tpmax < FLT_MIN;

        // Russian roulette
        if (!done && bounceID > 1 && rayType == Radiance) {
          float prob = tpmax;
          done = rng.next() > prob;
          throughput /= prob;
        }

        if (done) {
          if (weightBehind == 0.f)
            break;

          // Continue behind the blended surface
          ray = primaryRay;
          ray.tmin = tBehind;
          rayType = Radiance;
          shadeState = {};
          throughput = float3(weightBehind);
          weightBehind = 0.f;
          layer.albedo = float3(0.f);
          seeThrough = true;
          bounceID = 0;
        }
      }

      if (firstHit.hit()) {
        if (firstHit.type != HitRec::Light) {
          ps.color = float4(intensity,alpha);
        } else {
          // if we hit an invisible light with a primary ray we render
          // the background color:
          const dco::Light &light
              = getLight(onDevice.worlds[worldID].allLights, firstHit.objID, onDevice);
          if (light.visible) {
            ps.color = float4(intensity,1.f);
          }
        }
      }

      // if (ss.x == ss.frameSize.x/2 || ss.y == ss.frameSize.y/2) {
      //   ps.color = float4(1.f) - ps.color;
      // }
    }

    accumColor += ps.color;
    if (sampleID == 0 || ps.depth < closestSample.depth) {
      closestSample = ps;
    }
  }

  uint64_t clock_end = cycleCounter();
  if (rendererState.heatMapEnabled > 0.f) {
      float t = (clock_end - clock_begin)
          * (rendererState.heatMapScale / spp);
      accumColor = over(vec4f(heatMap(t), .5f), accumColor);
  }

  // Color gets accumulated, depth, IDs, etc. are
  // taken from first sample
  PixelSample finalSample = closestSample;
  finalSample.color = accumColor*(1.f/spp);
  if (rendererState.taaEnabled)
    frame.fillGBuffer(x, y, rendererState.accumID, finalSample);
  else
    frame.writeSample(x, y, rendererState.accumID, finalSample);
}

} // namespace visionaray
