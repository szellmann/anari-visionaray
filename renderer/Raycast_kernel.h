// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "renderer/common.h"
#include "renderer/VolumeIntegration.h"

namespace visionaray {

VSNRAY_FUNC
inline PixelSample renderSample(ScreenSample &ss, Ray ray, unsigned worldID,
    const DeviceObjectRegistry &onDevice, const RendererState &rendererState,
                                const dco::LightTile *lightTile)
{
  float4 bgColor = rendererState.bgColor;
  if (rendererState.bgImage.width())
    bgColor = tex2D(rendererState.bgImage,
                    float2(ss.x/float(ss.frameSize.x),ss.y/float(ss.frameSize.y)));

  PixelSample result;
  result.color = bgColor;
  result.depth = 1e31f;

  if (onDevice.TLSs[worldID].num_primitives() == 0)
    return result; // happens eg with TLSs of unsupported objects

  dco::World world = onDevice.worlds[worldID];
  if (!rendererState.useLightBVH)
    world.lightAccel = dco::createLightAccel(); // not valid

  hit_record<Ray, primitive<unsigned>> hr;
  if (world.numSurfaces)
    hr = intersectSurfaces(ray, onDevice.TLSs[worldID], /*shadow:*/false);

  bool hit = false;

  float3 surfaceColor{0.f};
  float surfaceAlpha = 0.f;
  while (true) { // all transparent surfaces
    if (!hr.hit) break;
    const auto &inst = onDevice.instances[hr.inst_id];
    const auto &group = onDevice.groups[inst.groupID];
    const auto &geom = onDevice.geometries[group.geoms[hr.geom_id]];
    const auto &mat = onDevice.materials[group.materials[hr.geom_id]];

    vec3f hitPos = ray.ori + hr.t * ray.dir;
    vec3f localHitPos = hr.isect_pos;
    vec2f uv{hr.u,hr.v};
    vec3f gn, sn;

    getNormals(geom, hr.prim_id, localHitPos, uv, gn, sn);

    vec3f worldNormal = gn;

    mat3 nxfm = getNormalTransform(inst, ray);
    gn = normalize(nxfm * gn);
    sn = normalize(nxfm * sn);

    vec3f gn_unflipped = gn;

    dco::AttributeRec attribs = getAttributes(geom,
                                              &inst,
                                              hitPos,
                                              worldNormal,
                                              localHitPos,
                                              gn,
                                              hr.prim_id,
                                              uv);

    vec3f tng{0.f};
    vec3f btng{0.f};
    float4 tng4 = getTangent(geom, hr.prim_id, localHitPos, uv);
    if (length(sn) > 0.f && length(tng4.xyz()) > 0.f) {
      tng = top_left(getTransform(inst, ray)) * tng4.xyz();
      tng = normalize(tng - sn * dot(sn, tng));
      btng = cross(sn, tng) * tng4.w;
      sn = getPerturbedNormal(
          mat, onDevice, attribs, localHitPos, hr.prim_id, tng, btng, sn);
    }
    const MaterialValues mv
        = getMaterialValues(mat, onDevice, attribs, localHitPos, hr.prim_id);
    const float3 color = getColor(mv);

    // That doesn't work for instances..
    float3 shadedColor{0.f};

    if (rendererState.renderMode == RenderMode::Default) {
      float3 viewDir = -ray.dir;
      auto safe_rcp = [](float f) { return f > 0.f ? 1.f/f : 0.f; };
      forEachLight(onDevice, world, lightTile, hitPos, ss.random, [&](const LightSample &ls) {
        float3 lightDir = normalize(ls.dir);
        const float NdotL = fmaxf(0.f,dot(sn,lightDir));

        if (NdotL == 0.f || ls.Le == float3(0.f))
          return;

        float3 bsdf = evalMaterial(mv,
                                   gn, sn,
                                   gn_unflipped,
                                   tng, btng,
                                   normalize(viewDir),
                                   lightDir);
        shadedColor += bsdf * ls.Le * NdotL * safe_rcp(ls.pdf);
      });

      shadedColor +=
          color * rendererState.ambientColor * rendererState.ambientRadiance;
    }
    else if (rendererState.renderMode == RenderMode::PrimitiveId)
      shadedColor = randomColor(hr.prim_id).xyz();
    else if (rendererState.renderMode == RenderMode::WorldPosition)
      shadedColor = attribs.worldPos;
    else if (rendererState.renderMode == RenderMode::ObjectPosition)
      shadedColor = attribs.objectPos;
    else if (rendererState.renderMode == RenderMode::Ng)
      shadedColor = (gn + float3(1.f)) * float3(0.5f);
    else if (rendererState.renderMode == RenderMode::Ns)
      shadedColor = (sn + float3(1.f)) * float3(0.5f);
    else if (rendererState.renderMode == RenderMode::Albedo)
      shadedColor = color;
    else if (rendererState.renderMode == RenderMode::Tangent)
      shadedColor = (tng + float3(1.f)) * float3(0.5f);
    else if (rendererState.renderMode == RenderMode::Bitangent)
      shadedColor = (btng + float3(1.f)) * float3(0.5f);
    else if (rendererState.renderMode == RenderMode::GeometryAttribute0)
      shadedColor = getAttribute(attribs, dco::Attribute::_0).xyz();
    else if (rendererState.renderMode == RenderMode::GeometryAttribute1)
      shadedColor = getAttribute(attribs, dco::Attribute::_1).xyz();
    else if (rendererState.renderMode == RenderMode::GeometryAttribute2)
      shadedColor = getAttribute(attribs, dco::Attribute::_2).xyz();
    else if (rendererState.renderMode == RenderMode::GeometryAttribute3)
      shadedColor = getAttribute(attribs, dco::Attribute::_3).xyz();
    else if (rendererState.renderMode == RenderMode::GeometryColor)
      shadedColor = getAttribute(attribs, dco::Attribute::Color).xyz();


    float a = getOpacity(mat, onDevice, attribs, localHitPos, hr.prim_id);
    surfaceColor += (1.f-surfaceAlpha) * a * shadedColor;
    surfaceAlpha += (1.f-surfaceAlpha) * a;

    if (!hit) {
      result.depth = hr.t;
      result.Ng = gn;
      result.Ns = sn;
      result.albedo = color;
      result.primId = hr.prim_id;
      result.objId = group.objIds[hr.geom_id];
      result.instId = inst.userID;
    }

    hit = true;

    if (surfaceAlpha < 0.999f) {
      hitPos = ray.ori + hr.t * ray.dir;
      const float eps = epsilonFrom(hitPos, ray.dir, hr.t);
      ray.tmin = hr.t + eps;
      hr = intersectSurfaces(ray, onDevice.TLSs[worldID], /*shadow:*/false);
    } else {
      ray.tmax = hr.t;
      break;
    }
  }

  auto hrl = intersectLights(ray, worldID, onDevice, 0);

  // Background
  if (hrl.hit) {
    auto &light = onDevice.lights[hrl.lightID];
    float4 intensity(0.f);
    if (light.type == dco::Light::HDRI) {
      intensity = float4(light.asHDRI.radiance(ray.dir), 1.f);
    } else if (light.type == dco::Light::Quad) {
      const float3 pos = ray.ori + hrl.t * ray.dir;
      intensity = float4(light.asQuad.radiance(pos), 1.f);
    }
    result.color = over(float4(surfaceColor, surfaceAlpha), intensity);
  } else {
    result.color = over(float4(surfaceColor, surfaceAlpha), bgColor);
  }

  dco::HitRecordVolume hrv;
  if (world.numVolumes)
    hrv = intersectVolumeBounds(ray, onDevice.TLSs[worldID]);

  if (hrv.hit) {
    const auto &inst = onDevice.instances[hrv.instID];
    const auto &group = onDevice.groups[inst.groupID];
    const dco::Volume &vol = onDevice.volumes[group.volumes[hrv.localID]];

    float3 color(0.f);
    float alpha = 0.f;

    mat4 invXfm = inverse(inst.xfms[0]);

    Ray localRay = ray;
    localRay.ori = (invXfm * float4(ray.ori, 1.f)).xyz();
    localRay.dir = (invXfm * float4(ray.dir, 0.f)).xyz();

    if (vol.type == dco::Volume::GaussianSplat) {
      rayMarchGaussianSplats(ss,
                             onDevice,
                             localRay,
                             vol,
                             color,
                             alpha);
    } else if (vol.field.type == dco::SpatialField::Unstructured) {
#if defined(FAKE_OWL_DEVICE_IR) && defined(__wasm32__)
      // Not on fakeOwl's WebGPU backend (yet): element marching traverses
      // a visionaray BVH4, which needs a SIMD ISA device code there lacks
#else
      // Unstructured volumes: element marching
      elementMarchVolume<0>(ss,
                            onDevice,
                            localRay,
                            vol,
                            world.allLights,
                            world.numLights,
                            rendererState.ambientColor,
                            rendererState.ambientRadiance,
                            rendererState.volumeSamplingRateInv,
                            color,
                            alpha);
#endif
    } else if (vol.gradientShading) {
      // All other field types, gradient shading on:
      rayMarchVolume<1>(ss,
                        onDevice,
                        localRay,
                        vol,
                        world.allLights,
                        world.numLights,
                        rendererState.ambientColor,
                        rendererState.ambientRadiance,
                        rendererState.volumeSamplingRateInv,
                        color,
                        alpha);
    } else {
      // All other field types, gradient shading off:
      rayMarchVolume<0>(ss,
                        onDevice,
                        localRay,
                        vol,
                        world.allLights,
                        world.numLights,
                        rendererState.ambientColor,
                        rendererState.ambientRadiance,
                        rendererState.volumeSamplingRateInv,
                        color,
                        alpha);
    }

    result.color = over(alpha*float4(color,1.f), result.color);
    result.Ng = float3{}; // TODO: gradient
    result.Ns = float3{}; // TODO..
    result.albedo = float3{}; // TODO..
    result.objId = group.objIds[hrv.localID];
    result.instId = inst.userID;

    hit = true;
  }

  return result;
}


// Gathers the lights for the surfaces that are visible in tile (tx,ty)
VSNRAY_FUNC
inline void renderLightTile(int tx, int ty,
                            uint2 size,
                            unsigned worldID,
                            const DeviceObjectRegistry &onDevice,
                            const RendererState &rendererState,
                            const dco::Frame &frame,
                            const dco::Camera &cam)
{
  constexpr int tileSize = dco::LightTile::Size;
  dco::LightTile &tile
      = frame.lightTiles[ty * dco::LightTile::count(size).x + tx];

  aabb bounds;
  bounds.invalidate();

  const dco::World &world = onDevice.worlds[worldID];
  if (world.numSurfaces) {
    Random rnd(tx, ty);
    // every other pixel; if others don't hit inside the box, they walk the BVH
    for (int y=ty*tileSize; y<min((ty+1)*tileSize,int(size.y)); y+=2) {
      for (int x=tx*tileSize; x<min((tx+1)*tileSize,int(size.x)); x+=2) {
        Ray ray = cam.primary_ray(
            rnd, float(x), float(y), float(size.x), float(size.y));
        ray = clipRay(ray, rendererState.clipPlanes, rendererState.numClipPlanes);
        auto hr = intersectSurfaces(ray, onDevice.TLSs[worldID], /*shadow:*/false);
        if (hr.hit)
          bounds.insert(ray.ori + hr.t * ray.dir);
      }
    }
  }

  tile.bounds = bounds;
  tile.numLights = 0;
  if (bounds.valid()) {
    // room for the pixels in between
    const float3 margin = bounds.size() * .1f;
    tile.bounds = aabb(bounds.min-margin, bounds.max+margin);
    gatherLights(world, tile);
  }
}

// Renders pixel (x,y); called once per pixel, from the renderer's
// for_each loop or from an OptiX raygen program
VSNRAY_FUNC
inline void renderPixelRaycast(int x, int y,
                               uint2 size,
                               unsigned worldID,
                               int frameID,
                               const DeviceObjectRegistry &onDevice,
                               const RendererState &rendererState,
                               const dco::Frame &frame,
                               const dco::Camera &cam)
{
  ScreenSample ss{x, y, frameID, size, {/*no RNG*/}};
  Ray ray;

  const dco::LightTile *lightTile = nullptr;
  if (frame.lightTiles) {
    lightTile = &frame.lightTiles[y/dco::LightTile::Size
        * dco::LightTile::count(size).x + x/dco::LightTile::Size];
  }

  uint64_t clock_begin = cycleCounter();

  float4 accumColor{0.f};
  PixelSample firstSample;
  int spp = rendererState.pixelSamples;

  for (int sampleID=0; sampleID<spp; ++sampleID) {

    ray = cam.primary_ray(
        ss.random, float(x), float(y), float(size.x), float(size.y));
#if 1
    ray.dbg = ss.debug();
#endif

    ray = clipRay(ray, rendererState.clipPlanes, rendererState.numClipPlanes);

    PixelSample ps = renderSample(ss,
            ray,
            worldID,
            onDevice,
            rendererState,
            lightTile);
    accumColor += ps.color;
    if (sampleID == 0) {
      firstSample = ps;
    }
  }

  // if (ss.x == ss.frameSize.x/2 || ss.y == ss.frameSize.y/2) {
  //   accumColor = float4(1.f) - accumColor;
  // }

  uint64_t clock_end = cycleCounter();
  if (rendererState.heatMapEnabled > 0.f) {
      float t = (clock_end - clock_begin)
          * (rendererState.heatMapScale / spp);
      accumColor = over(vec4f(heatMap(t), .5f), accumColor);
  }

  // Color gets accumulated, depth, IDs, etc. are
  // taken from first sample
  PixelSample finalSample = firstSample;
  finalSample.color = accumColor*(1.f/spp);
  frame.writeSample(x, y, rendererState.accumID, finalSample);
}

} // namespace visionaray
