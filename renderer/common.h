// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// ours
#include "common.h"
#include "DeviceCopyableObjects.h"
#include "DeviceObjectRegistry.h"

namespace visionaray {

VSNRAY_FUNC
inline uint64_t cycleCounter()
{
#if defined(__CUDA_ARCH__) || defined(VSNRAY_OWL_DEVICE_CODE)
  return ::clock64();
#elif defined(_MSC_VER) || defined(__CUDACC__) || defined(__HIPCC__)
  return clock();
#else
  return clock64();
#endif
}

VSNRAY_FUNC
inline float epsilonFrom(const vec3 &P, const vec3 &dir, float t)
{
  constexpr float ulpEpsilon = 0x1.fp-18;
  return max_element(vec4(abs(P), max_element(abs(dir)) * t)) * ulpEpsilon;
}

enum class RenderMode
{
  Default,
  PrimitiveId,
  WorldPosition,
  ObjectPosition,
  Ng,
  Ns,
  Tangent,
  Bitangent,
  Albedo,
  MotionVec,
  GeometryAttribute0,
  GeometryAttribute1,
  GeometryAttribute2,
  GeometryAttribute3,
  GeometryColor,
};

struct RendererState
{
  float4 bgColor{float3(0.f), 1.f};
#ifdef WITH_CUDA
  cuda_texture_ref<vector<4, unorm<8>>, 2> bgImage;
#elif defined(WITH_HIP)
  hip_texture_ref<vector<4, unorm<8>>, 2> bgImage;
#else
  texture_ref<vector<4, unorm<8>>, 2> bgImage;
#endif
  RenderMode renderMode{RenderMode::Default};
  int maxBounce{7};
  float fireflyClampThreshold{0.f};
  float4 *clipPlanes{nullptr};
  unsigned numClipPlanes{0};
  int sampleLimit{1024};
  int pixelSamples{1};
  int accumID{0};
  // TAA
  bool taaEnabled{false};
  float taaAlpha{0.3f};
  bool taaFilter{false};
  mat4 prevMV{mat4::identity()};
  mat4 prevPR{mat4::identity()};
  mat4 currMV{mat4::identity()};
  mat4 currPR{mat4::identity()};
  // Lights
  bool useLightBVH{true}; // path tracer
  bool mergeLightBVHNodes{true}; // ray caster
  // Volume
  float volumeSamplingRateInv{2.0f};
  // AO
  float3 ambientColor{1.f, 1.f, 1.f};
  float ambientRadiance{0.2f};
  float occlusionDistance{1e20f};
  int ambientSamples{1};
  // Heat map
  bool heatMapEnabled{false};
  float heatMapScale{.1f};

};

#ifdef WITH_OWL
// Launch parameters of the renderers' OWL raygen programs
// (optixLaunchParams); the launch size is the frame size
struct OwlLaunchParams
{
  DeviceObjectRegistry onDevice;
  RendererState rendererState;
  dco::Frame frame;
  dco::Camera cam;
  unsigned worldID;
  int frameID;
  int taaPass;
};
#endif

inline VSNRAY_FUNC
vec3 hsv2rgb(vec3 in)
{
    float      hh, p, q, t, ff;
    long        i;
    vec3         out;

    if(in.y <= 0.0) {       // < is bogus, just shuts up warnings
        out.x = in.z;
        out.y = in.z;
        out.z = in.z;
        return out;
    }
    hh = in.x;
    if(hh >= 360.0) hh = 0.0;
    hh /= 60.0;
    i = (long)hh;
    ff = hh - i;
    p = in.z * (1.0 - in.y);
    q = in.z * (1.0 - (in.y * ff));
    t = in.z * (1.0 - (in.y * (1.0 - ff)));

    switch(i) {
        case 0:
            out.x = in.z;
            out.y = t;
            out.z = p;
            break;
        case 1:
            out.x = q;
            out.y = in.z;
            out.z = p;
            break;
        case 2:
            out.x = p;
            out.y = in.z;
            out.z = t;
            break;

        case 3:
            out.x = p;
            out.y = q;
            out.z = in.z;
            break;
        case 4:
            out.x = t;
            out.y = p;
            out.z = in.z;
            break;
        case 5:
        default:
            out.x = in.z;
            out.y = p;
            out.z = q;
            break;
    }
    return out;
}

VSNRAY_FUNC
inline uint32_t getSphereIndex(const dco::Array &indexArray, unsigned primID)
{
  uint32_t index;
  if (indexArray.len > 0) {
    index = ((uint32_t *)indexArray.data)[primID];
  } else {
    index = primID;
  }
  return index;
}

VSNRAY_FUNC
inline uint2 getConeIndex(const dco::Array &indexArray, unsigned primID)
{
  uint2 index;
  if (indexArray.len > 0) {
    index = ((uint2 *)indexArray.data)[primID];
  } else {
    index = uint2(primID * 2, primID * 2 + 1);
  }
  return index;
}

VSNRAY_FUNC
inline uint2 getCylinderIndex(const dco::Array &indexArray, unsigned primID)
{
  uint2 index;
  if (indexArray.len > 0) {
    index = ((uint2 *)indexArray.data)[primID];
  } else {
    index = uint2(primID * 2, primID * 2 + 1);
  }
  return index;
}

VSNRAY_FUNC
inline uint3 getTriangleIndex(const dco::Array &indexArray, unsigned primID)
{
  uint3 index;
  if (indexArray.len > 0) {
    index = ((uint3 *)indexArray.data)[primID];
  } else {
    index = uint3(primID * 3, primID * 3 + 1, primID * 3 + 2);
  }
  return index;
}

VSNRAY_FUNC
inline uint4 getQuadIndex(const dco::Array &indexArray, unsigned primID)
{
  uint4 index;
  if (indexArray.len > 0) {
    index = ((uint4 *)indexArray.data)[primID/2]; // primID refers to triangles!
  } else {
    primID /= 2; // tri to quad
    index = uint4(primID * 4, primID * 4 + 1, primID * 4 + 2, primID * 4 + 3);
  }
  return index;
}

VSNRAY_FUNC
inline void getNormals(const dco::Geometry &geom,
                       unsigned primID,
                       const vec3 hitPos,
                       const vec2 uv,
                       vec3 &Ng,
                       vec3 &Ns)
{
  // TODO: doesn't work for instances yet
  if (geom.type == dco::Geometry::Triangle) {
    auto tri = geom.as<dco::Triangle>(primID);
    Ng = normalize(cross(tri.e1,tri.e2));
    if (geom.faceVarying.normal.len
        && geom.faceVarying.normal.typeInfo.dataType == ANARI_FLOAT32_VEC3) {
      uint3 index(3 * primID, 3 * primID + 1, 3 * primID + 2);
      auto *normals = (const vec3 *)geom.faceVarying.normal.data;
      vec3 n1 = normals[index.x];
      vec3 n2 = normals[index.y];
      vec3 n3 = normals[index.z];
      Ns = lerp_r(n1, n2, n3, uv.x, uv.y);
      Ns = normalize(Ns);
    } else if (geom.vertex.normal.len
        && geom.vertex.normal.typeInfo.dataType == ANARI_FLOAT32_VEC3) {
      uint3 index = getTriangleIndex(geom.index, primID);
      auto *normals = (const vec3 *)geom.vertex.normal.data;
      vec3 n1 = normals[index.x];
      vec3 n2 = normals[index.y];
      vec3 n3 = normals[index.z];
      Ns = lerp_r(n1, n2, n3, uv.x, uv.y);
      Ns = normalize(Ns);
    } else {
      Ns = Ng;
    }
  } else if (geom.type == dco::Geometry::Quad) {
    auto qtri = geom.as<dco::Triangle>(primID);
    Ng = normalize(cross(qtri.e1,qtri.e2));
    Ns = Ng;
  } else if (geom.type == dco::Geometry::Sphere) {
    auto sph = geom.as<dco::Sphere>(primID);
    Ng = normalize((hitPos-sph.center) / sph.radius);
    Ns = Ng;
  } else if (geom.type == dco::Geometry::Cone) {
    // reconstruct normal (see https://iquilezles.org/articles/intersectors/)
    auto cone = geom.as<dco::Cone>(primID);
    const vec3f ba = cone.v2 - cone.v1;
    const float m0 = dot(ba,ba);
    if (uv.x <= 0.f) {
      Ng = -ba*rsqrt(m0);
    } else if (uv.x >= 1) {
      Ng = ba*rsqrt(m0);
    } else {
      const float ra = cone.r1;
      const float rr = cone.r1 - cone.r2;
      const float hy = m0 + rr*rr;
      const float y = uv.y; // uv.y stores the unnormalized cone parameter t!
      const vec3f localPos = hitPos-cone.v1;
      Ng = normalize(m0*(m0*localPos+rr*ba*ra)-ba*hy*y);
    }
    Ns = Ng;
  } else if (geom.type == dco::Geometry::Cylinder) {
    auto cyl = geom.as<dco::Cylinder>(primID);
    vec3f axis = normalize(cyl.v2-cyl.v1);
    if (length(hitPos-cyl.v1) < cyl.radius)
      Ng = -axis;
    else if (length(hitPos-cyl.v2) < cyl.radius)
      Ng = axis;
    else {
      float t = dot(hitPos-cyl.v1, axis);
      vec3f pt = cyl.v1 + t * axis;
      Ng = normalize(hitPos-pt);
    }
    Ns = Ng;
  } else if (geom.type == dco::Geometry::BezierCurve) {
    float t = uv.x;
    vec3f curvePos = geom.as<dco::BezierCurve>(primID).f(t);
    Ng = normalize(hitPos-curvePos);
    Ns = Ng;
  } else if (geom.type == dco::Geometry::ISOSurface) {
    const auto &sf = geom.as<dco::ISOSurface>(0).field;
    float3 delta(sf.cellSize, sf.cellSize, sf.cellSize);
    delta *= float3(sf.voxelSpaceTransform(0,0),
                    sf.voxelSpaceTransform(1,1),
                    sf.voxelSpaceTransform(2,2));
    if (!sampleGradient(sf,sf.pointToVoxelSpace(hitPos),delta,Ng)) {
      Ng = vec3f(0.f);
    } else {
      Ng = normalize(Ng);
    }
    Ns = Ng;
  }
}

VSNRAY_FUNC
inline vec4 getTangent(
    const dco::Geometry &geom, unsigned primID, const vec3 hitPos, const vec2 uv)
{
  vec4f tng(0.f);

  if (geom.type == dco::Geometry::Triangle) {
    if (geom.faceVarying.tangent.len) {
      uint3 index(3 * primID, 3 * primID + 1, 3 * primID + 2);
      if (geom.faceVarying.tangent.typeInfo.dataType == ANARI_FLOAT32_VEC3) {
        auto *tangents = (const vec3 *)geom.faceVarying.tangent.data;
        vec3 tng1 = tangents[index.x];
        vec3 tng2 = tangents[index.y];
        vec3 tng3 = tangents[index.z];
        tng = vec4(lerp_r(tng1, tng2, tng3, uv.x, uv.y), 1.f);
      } else if (geom.faceVarying.tangent.typeInfo.dataType == ANARI_FLOAT32_VEC4) {
        auto *tangents = (const vec4 *)geom.faceVarying.tangent.data;
        vec4 tng1 = tangents[index.x];
        vec4 tng2 = tangents[index.y];
        vec4 tng3 = tangents[index.z];
        tng = lerp_r(tng1, tng2, tng3, uv.x, uv.y);
      }
    } else if (geom.vertex.tangent.len) {
      uint3 index = getTriangleIndex(geom.index, primID);
      if (geom.vertex.tangent.typeInfo.dataType == ANARI_FLOAT32_VEC3) {
        auto *tangents = (const vec3 *)geom.vertex.tangent.data;
        vec3 tng1 = tangents[index.x];
        vec3 tng2 = tangents[index.y];
        vec3 tng3 = tangents[index.z];
        tng = vec4(lerp_r(tng1, tng2, tng3, uv.x, uv.y), 1.f);
      } else if (geom.vertex.tangent.typeInfo.dataType == ANARI_FLOAT32_VEC4) {
        auto *tangents = (const vec4 *)geom.vertex.tangent.data;
        vec4 tng1 = tangents[index.x];
        vec4 tng2 = tangents[index.y];
        vec4 tng3 = tangents[index.z];
        tng = lerp_r(tng1, tng2, tng3, uv.x, uv.y);
      }
    }
  }

  return tng;
}

VSNRAY_FUNC
#if defined(__CUDACC__) || (defined(FAKE_OWL_DEVICE_IR) && defined(__wasm32__))
static __noinline__
#else
inline
#endif
vec4 getAttribute(const dco::Geometry &geom,
                  const dco::Instance *inst,
                  dco::Attribute attrib,
                  unsigned primID,
                  const vec2 uv)
{
  vec4f color{0.f, 0.f, 0.f, 1.f};

  if (attrib == dco::Attribute::None)
    return color;

  if ((int)attrib >= 5) // hit attributes!
    return color;

  dco::Array faceVaryingColors = geom.faceVarying.attributes[(int)attrib];
  dco::Array vertexColors = geom.vertex.attributes[(int)attrib];
  dco::Array primitiveColors = geom.primitiveAttributes[(int)attrib];
  dco::Uniform geometryColor = geom.uniformAttributes[(int)attrib];

  const TypeInfo &faceVaryingColorInfo = faceVaryingColors.typeInfo;
  const TypeInfo &vertexColorInfo = vertexColors.typeInfo;
  const TypeInfo &primitiveColorInfo = primitiveColors.typeInfo;

  // vertex colors take precedence over primitive colors
  if (faceVaryingColors.len > 0) {
    if (geom.type == dco::Geometry::Triangle) {
      uint3 index(3 * primID,
                  3 * primID + 1,
                  3 * primID + 2);
      const auto *source1
          = (const uint8_t *)faceVaryingColors.data
              + index.x * faceVaryingColorInfo.sizeInBytes;
      const auto *source2
          = (const uint8_t *)faceVaryingColors.data
              + index.y * faceVaryingColorInfo.sizeInBytes;
      const auto *source3
          = (const uint8_t *)faceVaryingColors.data
              + index.z * faceVaryingColorInfo.sizeInBytes;
      vec4f c1 = toRGBA(source1, faceVaryingColorInfo);
      vec4f c2 = toRGBA(source2, faceVaryingColorInfo);
      vec4f c3 = toRGBA(source3, faceVaryingColorInfo);
      color = lerp_r(c1, c2, c3, uv.x, uv.y);
    }
    else if (geom.type == dco::Geometry::Quad) {
      uint4 index(4 * primID,
                  4 * primID + 1,
                  4 * primID + 2,
                  4 * primID + 3);
      const auto *source1
          = (const uint8_t *)faceVaryingColors.data
              + index.x * faceVaryingColorInfo.sizeInBytes;
      const auto *source2
          = (const uint8_t *)faceVaryingColors.data
              + index.y * faceVaryingColorInfo.sizeInBytes;
      const auto *source3
          = (const uint8_t *)faceVaryingColors.data
              + index.z * faceVaryingColorInfo.sizeInBytes;
      const auto *source4
          = (const uint8_t *)faceVaryingColors.data
              + index.w * faceVaryingColorInfo.sizeInBytes;
      vec4f c1 = toRGBA(source1, faceVaryingColorInfo);
      vec4f c2 = toRGBA(source2, faceVaryingColorInfo);
      vec4f c3 = toRGBA(source3, faceVaryingColorInfo);
      vec4f c4 = toRGBA(source4, faceVaryingColorInfo);
      if (primID%2==0)
        color = lerp_r(c1, c2, c4, uv.x, uv.y);
      else
        color = lerp_r(c3, c4, c2, 1.f-uv.x, 1.f-uv.y);
    }
  } else if (vertexColors.len > 0) {
    if (geom.type == dco::Geometry::Triangle) {
      uint3 index = getTriangleIndex(geom.index, primID);
      const auto *source1
          = (const uint8_t *)vertexColors.data
              + index.x * vertexColorInfo.sizeInBytes;
      const auto *source2
          = (const uint8_t *)vertexColors.data
              + index.y * vertexColorInfo.sizeInBytes;
      const auto *source3
          = (const uint8_t *)vertexColors.data
              + index.z * vertexColorInfo.sizeInBytes;
      vec4f c1 = toRGBA(source1, vertexColorInfo);
      vec4f c2 = toRGBA(source2, vertexColorInfo);
      vec4f c3 = toRGBA(source3, vertexColorInfo);
      color = lerp_r(c1, c2, c3, uv.x, uv.y);
    }
    else if (geom.type == dco::Geometry::Quad) {
      uint4 index = getQuadIndex(geom.index, primID);
      const auto *source1
          = (const uint8_t *)vertexColors.data
              + index.x * vertexColorInfo.sizeInBytes;
      const auto *source2
          = (const uint8_t *)vertexColors.data
              + index.y * vertexColorInfo.sizeInBytes;
      const auto *source3
          = (const uint8_t *)vertexColors.data
              + index.z * vertexColorInfo.sizeInBytes;
      const auto *source4
          = (const uint8_t *)vertexColors.data
              + index.w * vertexColorInfo.sizeInBytes;
      vec4f c1 = toRGBA(source1, vertexColorInfo);
      vec4f c2 = toRGBA(source2, vertexColorInfo);
      vec4f c3 = toRGBA(source3, vertexColorInfo);
      vec4f c4 = toRGBA(source4, vertexColorInfo);
      if (primID%2==0)
        color = lerp_r(c1, c2, c4, uv.x, uv.y);
      else
        color = lerp_r(c3, c4, c2, 1.f-uv.x, 1.f-uv.y);
    }
    else if (geom.type == dco::Geometry::Sphere) {
      uint32_t index = getSphereIndex(geom.index, primID);
      const auto *source
          = (const uint8_t *)vertexColors.data
              + index * vertexColorInfo.sizeInBytes;
      color = toRGBA(source, vertexColorInfo);
    }
    else if (geom.type == dco::Geometry::Cone) {
      uint2 index = getConeIndex(geom.index, primID);
      const auto *source1
          = (const uint8_t *)vertexColors.data
              + index.x * vertexColorInfo.sizeInBytes;
      const auto *source2
          = (const uint8_t *)vertexColors.data
              + index.y * vertexColorInfo.sizeInBytes;
      vec4f c1 = toRGBA(source1, vertexColorInfo);
      vec4f c2 = toRGBA(source2, vertexColorInfo);
      color = lerp_r(c1, c2, uv.x);
    }
    else if (geom.type == dco::Geometry::Cylinder) {
      uint2 index = getCylinderIndex(geom.index, primID);
      const auto *source1
          = (const uint8_t *)vertexColors.data
              + index.x * vertexColorInfo.sizeInBytes;
      const auto *source2
          = (const uint8_t *)vertexColors.data
              + index.y * vertexColorInfo.sizeInBytes;
      vec4f c1 = toRGBA(source1, vertexColorInfo);
      vec4f c2 = toRGBA(source2, vertexColorInfo);
      color = lerp_r(c1, c2, uv.x);
    }
  } else if (primitiveColors.len > 0) {
    const auto *source
        = (const uint8_t *)primitiveColors.data
            + primID * primitiveColorInfo.sizeInBytes;
    color = toRGBA(source, primitiveColorInfo);
  } else if (geometryColor.isSet) {
    color = geometryColor.value;
  } else if (inst && inst->uniformAttributes[(int)attrib].isSet) {
    color = inst->uniformAttributes[(int)attrib].value;
  }

  return color;
}

VSNRAY_FUNC
inline dco::AttributeRec getAttributes(const dco::Geometry &geom,
                                       const dco::Instance *inst,
                                       float3 worldPos,
                                       float3 worldNormal,
                                       float3 objectPos,
                                       float3 objectNormal,
                                       unsigned primID,
                                       const vec2 uv)
{
  dco::AttributeRec res;
  res.geom = &geom;
  res.inst = inst;
  res.primID = primID;
  res.uv = uv;
  res.worldPos = worldPos;
  res.worldNormal = worldNormal;
  res.objectPos = objectPos;
  res.objectNormal = objectNormal;
  return res;
}

// Looks up a single attribute; only do that when it's needed
VSNRAY_FUNC
inline vec4 getAttribute(const dco::AttributeRec &attribs, dco::Attribute attrib)
{
  switch (attrib) {
  case dco::Attribute::WorldPos: return float4(attribs.worldPos,1.f);
  case dco::Attribute::WorldNormal: return float4(attribs.worldNormal,1.f);
  case dco::Attribute::ObjectPos: return float4(attribs.objectPos,1.f);
  case dco::Attribute::ObjectNormal: return float4(attribs.objectNormal,1.f);
  default: break;
  }

  if (!attribs.geom)
    return float4(0.f,0.f,0.f,1.f);

  return getAttribute(
      *attribs.geom, attribs.inst, attrib, attribs.primID, attribs.uv);
}

// Out of line, getSample() keeps the CUDA kernels much smaller. Not so with
// OWL: OWL fixes the OptiX continuation stack at 2 KB, which the raycaster's
// raygen program about fills already. Calling getSample() out of line
// overflows that stack, and the raycaster silently reads garbage
VSNRAY_FUNC
#if defined(__CUDACC__) && !defined(VSNRAY_OWL_DEVICE_CODE)
static __noinline__
#else
inline
#endif
vec4 getSample(const dco::Sampler &samp,
               const DeviceObjectRegistry &onDevice,
               const dco::AttributeRec &attribs,
               float3 objPos,
               unsigned primID)
{
  if (samp.type == dco::Sampler::Primitive) {
    const TypeInfo &info = samp.asPrimitive.typeInfo;
    const auto *source = samp.asPrimitive.data
        + (primID * info.sizeInBytes) + (samp.asPrimitive.offset * info.sizeInBytes);
    return toRGBA(source, info);
  } else if (samp.type == dco::Sampler::Transform) {
    vec4f inAttr = getAttribute(attribs, samp.inAttribute);
    return samp.outTransform * inAttr + samp.outOffset;
  } else if (samp.type == dco::Sampler::Volume) {
    vec4f inPos(objPos,1.f);
    inPos = samp.inTransform * inPos + samp.inOffset;
    //std::cout << inPos << '\n';
    const auto &vol = onDevice.volumes[samp.asVolume.volID];
    const auto &sf  = vol.field;
    const auto &P = sf.pointToVoxelSpace(inPos.xyz());
    float v = 0.f;
    vec4f s{0.f, 0.f, 0.f, 1.f};
    if (sampleField(sf,P,v)) {
      // TODO: support other volume types:
      s = postClassify(vol.asTransferFunction1D,v);
    }
    return samp.outTransform * s + samp.outOffset;
  } else {
    vec4f inAttr = getAttribute(attribs, samp.inAttribute);

    inAttr = samp.inTransform * inAttr + samp.inOffset;

    vec4f s{0.f, 0.f, 0.f, 1.f};

    if (samp.type == dco::Sampler::Image1D)
      s = tex1D(samp.asImage1D, inAttr.x);
    else if (samp.type == dco::Sampler::Image2D)
      s = tex2D(samp.asImage2D, inAttr.xy());
    else if (samp.type == dco::Sampler::Image3D)
      s = tex3D(samp.asImage3D, inAttr.xyz());

    return samp.outTransform * s + samp.outOffset;
  }
}

VSNRAY_FUNC
inline vec4 getRGBA(const dco::MaterialParamRGB &param,
                    const DeviceObjectRegistry &onDevice,
                    const dco::AttributeRec &attribs,
                    float3 objPos,
                    unsigned primID)
{
  if (param.samplerID < UINT_MAX)
    return getSample(
        onDevice.samplers[param.samplerID], onDevice, attribs, objPos, primID);
  else if (param.attribute != dco::Attribute::None)
    return getAttribute(attribs, param.attribute);
  else
    return vec4f(param.rgb, 1.f);
}

VSNRAY_FUNC
inline vec2 getUV(const dco::MaterialParamUV &param,
                  const DeviceObjectRegistry &onDevice,
                  const dco::AttributeRec &attribs,
                  float3 objPos,
                  unsigned primID)
{
  if (param.samplerID < UINT_MAX)
    return getSample(
        onDevice.samplers[param.samplerID], onDevice, attribs, objPos, primID).xy();
  else if (param.attribute != dco::Attribute::None)
    return getAttribute(attribs, param.attribute).xy();
  else
    return param.uv;
}

VSNRAY_FUNC
inline float getF(const dco::MaterialParamF &param,
                  const DeviceObjectRegistry &onDevice,
                  const dco::AttributeRec &attribs,
                  float3 objPos,
                  unsigned primID)
{
  if (param.samplerID < UINT_MAX)
    return getSample(
        onDevice.samplers[param.samplerID], onDevice, attribs, objPos, primID).x;
  else if (param.attribute != dco::Attribute::None)
    return getAttribute(attribs, param.attribute).x;
  else
    return param.f;
}

VSNRAY_FUNC
inline vec4 getColorMatte(const dco::Material &mat,
                          const DeviceObjectRegistry &onDevice,
                          const dco::AttributeRec &attribs,
                          float3 objPos,
                          unsigned primID)
{
  return getRGBA(mat.asMatte.color, onDevice, attribs, objPos, primID);
}

VSNRAY_FUNC
inline vec4 getColorPBM(const dco::Material &mat,
                        const DeviceObjectRegistry &onDevice,
                        const dco::AttributeRec &attribs,
                        float3 objPos,
                        unsigned primID)
{
  const float metallic = getF(
      mat.asPhysicallyBased.metallic, onDevice, attribs, objPos, primID);
  vec4f color = getRGBA(
      mat.asPhysicallyBased.baseColor, onDevice, attribs, objPos, primID);
  return lerp_r(color, vec4f(0.f, 0.f, 0.f, color.w), metallic);
}

VSNRAY_FUNC
inline vec4 getColor(const dco::Material &mat,
                     const DeviceObjectRegistry &onDevice,
                     const dco::AttributeRec &attribs,
                     float3 objPos,
                     unsigned primID)
{
  vec4f color{0.f, 0.f, 0.f, 1.f};
  if (mat.type == dco::Material::Matte)
    color = getColorMatte(mat, onDevice, attribs, objPos, primID);
  else if (mat.type == dco::Material::PhysicallyBased) {
    color = getColorPBM(mat, onDevice, attribs, objPos, primID);
  }
  return color;
}

VSNRAY_FUNC
inline float getOpacity(const dco::Material &mat,
                        const DeviceObjectRegistry &onDevice,
                        const dco::AttributeRec &attribs,
                        float3 objPos,
                        unsigned primID)
{
  if (mat.isOpaque())
    return 1.f;

  float opacity = 1.f;
  dco::AlphaMode mode{dco::AlphaMode::Opaque};
  float cutoff = 0.5f;

  if (mat.type == dco::Material::Matte) {
    vec4f color = getColorMatte(mat, onDevice, attribs, objPos, primID);
    opacity = color.w * getF(mat.asMatte.opacity, onDevice, attribs, objPos, primID);
    mode = mat.asMatte.alphaMode;
    cutoff = mat.asMatte.alphaCutoff;
  } else if (mat.type == dco::Material::PhysicallyBased) {
    vec4f color = getRGBA(
        mat.asPhysicallyBased.baseColor, onDevice, attribs, objPos, primID);
    opacity = color.w *
        getF(mat.asPhysicallyBased.opacity, onDevice, attribs, objPos, primID);
    mode = mat.asPhysicallyBased.alphaMode;
    cutoff = mat.asPhysicallyBased.alphaCutoff;
  }

  if (mode == dco::AlphaMode::Opaque)
    return 1.f;
  else if (mode == dco::AlphaMode::Blend)
    return opacity;
  else // mode==Mask
    return opacity >= cutoff ? 1.f : 0.f;
}

VSNRAY_FUNC
inline float3 getEmission(const dco::Material &mat,
                          const DeviceObjectRegistry &onDevice,
                          const dco::AttributeRec &attribs,
                          float3 objPos,
                          unsigned primID)
{
  if (mat.type == dco::Material::PhysicallyBased) {
    vec3 emissive = getRGBA(
        mat.asPhysicallyBased.emissive, onDevice, attribs, objPos, primID).xyz();
    return emissive;
  }

  return float3(0.f);
}

VSNRAY_FUNC
inline float getTransmission(const dco::Material &mat,
                             const DeviceObjectRegistry &onDevice,
                             const dco::AttributeRec &attribs,
                             float3 objPos,
                             unsigned primID)
{
  if (mat.isTransmissive()) {
    const float transmission = getF(
        mat.asPhysicallyBased.transmission, onDevice, attribs, objPos, primID);
    if (transmission <= 0.f)
      return 0.f;
    // metals don't transmit:
    return transmission * (1.f - getF(
        mat.asPhysicallyBased.metallic, onDevice, attribs, objPos, primID));
  } else {
    return 0.f;
  }
}

VSNRAY_FUNC
inline float getIOR(const dco::Material &mat)
{
  if (mat.type == dco::Material::PhysicallyBased) {
    return mat.asPhysicallyBased.ior;
  } else {
    return 1.f;
  }
}

// Absorption coefficient of the medium enclosed by the surface
VSNRAY_FUNC
inline float3 getAbsorption(const dco::Material &mat)
{
  if (mat.isTransmissive())
    return mat.asPhysicallyBased.absorption;
  else
    return float3(0.f);
}

// Transmittance for an optical depth
VSNRAY_FUNC
inline float3 beerLambert(const float3 &tau)
{
  return float3(expf(-fmaxf(0.f,tau.x)),
                expf(-fmaxf(0.f,tau.y)),
                expf(-fmaxf(0.f,tau.z)));
}

// Material parameters at a hit, evaluated once and shared by eval and sampling
struct MaterialValues
{
  dco::Material::Type type;
  float3 baseColor;
  // PhysicallyBased only; those of unused lobes aren't looked up:
  float metallic;
  float roughness;
  float transmission;
  float ior;
  float anisotropyStrength;
  float anisotropyRotation;
  float2 anisotropyDirection;
  float clearcoat;
  float clearcoatRoughness;
  float3 sheenColor;
  float sheenRoughness;
};

VSNRAY_FUNC
inline MaterialValues getMaterialValues(const dco::Material &mat,
                                        const DeviceObjectRegistry &onDevice,
                                        const dco::AttributeRec &attribs,
                                        float3 objPos,
                                        unsigned primID)
{
  MaterialValues mv;
  memset(&mv,0,sizeof(mv));
  mv.type = mat.type;

  if (mat.type == dco::Material::Matte) {
    mv.baseColor = getColorMatte(mat, onDevice, attribs, objPos, primID).xyz();
  } else if (mat.type == dco::Material::PhysicallyBased) {
    const auto &pbm = mat.asPhysicallyBased;

    mv.baseColor = getRGBA(pbm.baseColor, onDevice, attribs, objPos, primID).xyz();
    mv.metallic = getF(pbm.metallic, onDevice, attribs, objPos, primID);
    mv.roughness = getF(pbm.roughness, onDevice, attribs, objPos, primID);
    mv.ior = pbm.ior;

    // metals don't transmit:
    if (mat.isTransmissive() && mv.metallic < 1.f)
      mv.transmission = getF(pbm.transmission, onDevice, attribs, objPos, primID);

    mv.anisotropyStrength
        = getF(pbm.anisotropyStrength, onDevice, attribs, objPos, primID);
    if (mv.anisotropyStrength > 0.f) {
      mv.anisotropyDirection
          = getUV(pbm.anisotropyDirection, onDevice, attribs, objPos, primID);
      mv.anisotropyRotation
          = getF(pbm.anisotropyRotation, onDevice, attribs, objPos, primID);
    }

    mv.clearcoat = getF(pbm.clearcoat, onDevice, attribs, objPos, primID);
    if (mv.clearcoat > 0.f) {
      mv.clearcoatRoughness
          = getF(pbm.clearcoatRoughness, onDevice, attribs, objPos, primID);
    }

    mv.sheenColor = getRGBA(pbm.sheenColor, onDevice, attribs, objPos, primID).xyz();
    if (max_element(mv.sheenColor) > 0.f) {
      mv.sheenRoughness
          = getF(pbm.sheenRoughness, onDevice, attribs, objPos, primID);
    }
  }

  return mv;
}

// Same as getColor(mat,...)
VSNRAY_FUNC
inline float3 getColor(const MaterialValues &mv)
{
  return lerp_r(mv.baseColor, float3(0.f), mv.metallic);
}

VSNRAY_FUNC
inline vec3 getPerturbedNormal(const dco::Material &mat,
                               const DeviceObjectRegistry &onDevice,
                               const dco::AttributeRec &attribs,
                               float3 objPos,
                               unsigned primID,
                               const vec3 T, const vec3 B, const vec3 N)
{
  vec3f pn = N;

  mat3 TBN(T,B,N);
  if (mat.type == dco::Material::PhysicallyBased) {
    if (onDevice.samplers && dco::validHandle(mat.asPhysicallyBased.normal.samplerID)) {
      const auto &samp = onDevice.samplers[mat.asPhysicallyBased.normal.samplerID];
      vec4 s = getSample(samp, onDevice, attribs, objPos, primID);
      vec3 tbnN = s.xyz() * 2.f - vec3(1.f);
      if (length(tbnN) > 0.f) {
        vec3f objN = normalize(TBN * tbnN);
        //pn = lerp_r(N, objN, 0.5f); // encode in outTransform!
        pn = objN;
      }
    }
  }

  return pn;
}

VSNRAY_FUNC
inline mat4 getTransform(const dco::Instance &inst, const Ray &ray)
{
  if (inst.type == dco::Instance::Transform) {
    return inst.xfms[0];
  } else if (inst.type == dco::Instance::MotionTransform) {
    float rayTime = clamp(ray.time, inst.time.min, inst.time.max);

    float time01 = (rayTime - inst.time.min) / (inst.time.max - inst.time.min);

    unsigned ID1 = unsigned(float(inst.len-1) * time01);
    unsigned ID2 = min((unsigned)inst.len-1, ID1+1);

    float frac = time01 * (inst.len-1) - ID1;

    return lerp_r(inst.xfms[ID1], inst.xfms[ID2], frac);
  }

  return {};
}

VSNRAY_FUNC
inline mat3 getNormalTransform(const dco::Instance &inst, const Ray &ray)
{
  if (inst.type == dco::Instance::Transform) {
    return inst.normalXfms[0];
  } else if (inst.type == dco::Instance::MotionTransform) {

    float rayTime = clamp(ray.time, inst.time.min, inst.time.max);

    float time01 = (rayTime - inst.time.min) / (inst.time.max - inst.time.min);

    unsigned ID1 = unsigned(float(inst.len-1) * time01);
    unsigned ID2 = min((unsigned)inst.len-1, ID1+1);

    float frac = time01 * (inst.len-1) - ID1;

    return lerp_r(inst.normalXfms[ID1],
                  inst.normalXfms[ID2],
                  frac);
  }

  return {};
}

//=========================================================
// BSDF eval
//=========================================================

VSNRAY_FUNC
inline float pow2(float f)
{
  return f*f;
}

VSNRAY_FUNC
inline float pow5(float f)
{
  return f*f*f*f*f;
}

// From: https://google.github.io/filament/Filament.html
VSNRAY_FUNC
inline vec3 F_Schlick(float u, vec3 f0)
{
  return f0 + (vec3f(1.f) - f0) * pow5(1.f - u);
}

VSNRAY_FUNC
inline float F_Schlick(float u, float f0)
{
  return f0 + (1.f - f0) * pow5(1.f - u);
}

// Total internal reflection at a microfacet with cosine u
VSNRAY_FUNC
inline bool isTIR(float u, float eta_i, float eta_t)
{
  return pow2(eta_i/eta_t) * fmaxf(0.f, 1.f - u*u) >= 1.f;
}

// Schlick for dielectric interfaces that can be hit from both sides; uses the
// angle on the optically thinner side
VSNRAY_FUNC
inline vec3 F_Schlick(float u, vec3 f0, float eta_i, float eta_t)
{
  if (eta_i <= eta_t) return F_Schlick(u, f0);
  if (isTIR(u, eta_i, eta_t)) return vec3(1.f);
  return F_Schlick(sqrtf(1.f - pow2(eta_i/eta_t) * fmaxf(0.f, 1.f - u*u)), f0);
}

// Fresnel term for the probability of picking the specular lobe. Bounded with
// transmission, as there might still be microfacets that refract; the
// transmissive lobe handles total internal reflection, too
VSNRAY_FUNC
inline float specularLobeFresnel(
    float NdotV, vec3 f0, float transmission, float eta_i, float eta_t)
{
  if (transmission <= 0.f) return rgb_to_luminance(F_Schlick(NdotV, f0));
  return fminf(0.5f, rgb_to_luminance(F_Schlick(NdotV, f0, eta_i, eta_t)));
}

// Indices of refraction on the viewer's side (eta_i), and on the other side
VSNRAY_FUNC
inline void getEtas(float ior, bool entering, float &eta_i, float &eta_t)
{
  // the half vector is undefined if the indices match
  if (fabsf(ior-1.f) < 1e-3f) ior = 1.001f;
  eta_i = entering ? 1.0f : ior;
  eta_t = entering ? ior : 1.0f;
}

VSNRAY_FUNC
inline float F_Schlick(float u, float f0, float f90)
{
  return f0 + (f90 - f0) * pow5(1.f - u);
}

VSNRAY_FUNC
inline float Fd_Lambert()
{
  return constants::inv_pi<float>();
}

VSNRAY_FUNC
inline float Fd_Burley(float NdotV, float NdotL, float LdotH, float roughness)
{
  float f90 = 0.5f + 2.f * roughness * LdotH * LdotH;
  float lightScatter = F_Schlick(NdotL, 1.f, f90);
  float viewScatter = F_Schlick(NdotV, 1.f, f90);
  return lightScatter * viewScatter * constants::inv_pi<float>();
}

VSNRAY_FUNC
inline float D_GGX(float NdotH, float roughness, float EPS)
{
  float alpha = roughness;
  float alpha2 = alpha * alpha;

  float d = (NdotH * alpha2 - NdotH) * NdotH + 1.f;
  float denom = constants::pi<float>() * d * d;
  return alpha2 / fmaxf(EPS, denom);
  //float denom
  //  = constants::pi<float>()*pow2(NdotH*NdotH*(alpha*alpha-1.f)+1.f);
  //if (denom==0.f) denom = EPS;
  //return (alpha*alpha*heaviside(NdotH)) / denom;
}

VSNRAY_FUNC
inline float D_GGX_Anisotropic(float NdotH, float TdotH, float BdotH, float at, float ab)
{
  float a2 = at*ab;
  float3 v(ab * TdotH, at * BdotH, a2 * NdotH);
  float v2 = fmaxf(dot(v,v),1e-14f);
  float w2 = a2 / v2;
  return a2 * w2 * w2 * constants::inv_pi<float>();
}

VSNRAY_FUNC
inline float G_SmithGGX(float NdotL, float NdotV, float roughness)
{
  float alpha = roughness;
  return ((2.f * NdotL) / (NdotL + sqrtf(alpha*alpha + (1.f-alpha*alpha) * NdotL*NdotL)))
    *    ((2.f * NdotV) / (NdotV + sqrtf(alpha*alpha + (1.f-alpha*alpha) * NdotV*NdotV)));
}

VSNRAY_FUNC
inline float V_SmithGGX(float NdotV, float NdotL, float roughness)
{
#if 0
  // full variant, equivalent to G/(4*(n*v)*(n*l))
  constexpr float EPS = 1e-14f;
  float alpha = roughness;
  float denom = 4.f * NdotV * NdotL;
  return G_SmithGGX(NdotL, NdotV, roughness) / max(EPS,denom);
#else
  // equivalent but simplified:
  float alpha = roughness;
  float GGXV = 1.f / (NdotV + sqrtf(alpha*alpha + (1.f-alpha*alpha) * NdotV*NdotV));
  float GGXL = 1.f / (NdotL + sqrtf(alpha*alpha + (1.f-alpha*alpha) * NdotL*NdotL));
  return 0.5f / (GGXV + GGXL);
#endif
}

VSNRAY_FUNC
inline float V_SmithGGXCorrelated(float NdotV, float NdotL, float roughness)
{
  // height-correlated Smith function - accorcing to Heitz
  // correlating masking and shading is a bit more accurate:
  float alpha = roughness;
  float a2 = alpha * alpha;
  float GGXV = NdotL * sqrtf(a2 + (1.f - a2) * NdotV * NdotV);
  float GGXL = NdotV * sqrtf(a2 + (1.f - a2) * NdotL * NdotL);
  return 0.5f / (GGXV + GGXL);
}

VSNRAY_FUNC
inline float V_Kelemen(float LdotH, const float EPS)
{
  return 0.25f / fmaxf(EPS, (LdotH * LdotH));
}

VSNRAY_FUNC
inline float mapRoughness(float roughness)
{
  return fmaxf(0.045f, roughness);
}

// Half vector for refraction (Walter et al. 2007), and the Jacobian dH/dL;
// returns false if no microfacet refracts viewDir into lightDir
VSNRAY_FUNC
inline bool getRefractionHalfVector(const float3 &lightDir,
                                    const float3 &viewDir,
                                    const float3 &Ns,
                                    float eta_i, float eta_t,
                                    float3 &H,
                                    float &VdotH,
                                    float &jacobian)
{
  H = viewDir * eta_i + lightDir * eta_t;
  float lenH = length(H);
  if (lenH <= 1e-4f) return false;

  H /= lenH;
  if (dot(Ns,H) < 0.f) H = -H;

  VdotH = dot(viewDir,H);
  float LdotH = dot(lightDir,H);
  if (VdotH <= 0.f || LdotH >= 0.f) return false;

  float denom = eta_i * VdotH + eta_t * LdotH;
  jacobian = (eta_t * eta_t * -LdotH) / fmaxf(1e-14f, denom * denom);
  return true;
}

// BTDF without Fresnel and color. We don't scale radiance by the squared
// relative IOR; that cancels out when leaving the medium again
VSNRAY_FUNC
inline float evalGGXTransmission(const float3 &lightDir,
                                 const float3 &viewDir,
                                 const float3 &Ns,
                                 float alpha,
                                 float eta_i, float eta_t,
                                 float &VdotH)
{
  constexpr float EPS = 1e-14f;
  float3 H;
  float jacobian;
  if (!getRefractionHalfVector(
          lightDir, viewDir, Ns, eta_i, eta_t, H, VdotH, jacobian))
    return 0.f;

  const float NdotV = fmaxf(EPS,dot(Ns,viewDir));
  const float NdotL = fmaxf(EPS,-dot(Ns,lightDir));
  float D = D_GGX(fmaxf(EPS,dot(Ns,H)), alpha, EPS);
  // V includes 1/(4*(n*v)*(n*l))
  float V = V_SmithGGXCorrelated(NdotV, NdotL, alpha);
  return 4.f * D * V * VdotH * jacobian;
}

VSNRAY_FUNC
inline void pdfGGXVNDF(const float3 &lightDir,
                       const float3 &viewDir,
                       bool anisotropicSpecular,
                       float alpha_x, float alpha_y,
                       float alpha, // isotropic, for the transmissive lobe
                       float eta_i, float eta_t,
                       const vec3 Ng, const vec3 Ns,
                       const vec3 Ng_unflipped,
                       // tangent/bitangent transformed by anisotropic direction:
                       const vec3 anisotropicT, const vec3 anisotropicB,
                       float &pdfSpec,
                       float &pdfTrans)
{
  constexpr float EPS = 1e-14f;

  // calculate specular PDF:
  pdfSpec = 0.f, pdfTrans = 0.f;
  const float NdotL = dot(Ns,lightDir);
  const float NdotV = fmaxf(EPS,dot(Ns,viewDir));

  if (NdotL > 0.f) {
    float3 H = viewDir+lightDir;
    float lenH = length(H);

    if (lenH > 1e-4f) {
      H /= lenH;

      float NdotH = fmaxf(EPS,dot(Ns,H));
      float VdotH = fmaxf(EPS,dot(viewDir,H));

      float D, G1;

      if (!anisotropicSpecular) {
        const float alpha_x2 = alpha_x * alpha_x;
        D = D_GGX(NdotH, alpha_x, EPS);
        G1 = 2.f*NdotV / (NdotV+sqrtf(alpha_x2 + (1.f-alpha_x2) * NdotV * NdotV));
      } else {
        const float alpha_x2 = alpha_x * alpha_x;
        const float alpha_y2 = alpha_y * alpha_y;
        const float TdotH = dot(anisotropicT,H);
        const float BdotH = dot(anisotropicB,H);
        D = D_GGX_Anisotropic(NdotH, TdotH, BdotH, alpha_x, alpha_y);

        const float TdotV = dot(anisotropicT,viewDir);
        const float BdotV = dot(anisotropicB,viewDir);

        const float alpha_v = sqrtf(TdotV * TdotV * alpha_x2 + BdotV * BdotV * alpha_y2);
        const float alpha_v2 = alpha_v * alpha_v;
        G1 = 2.f*NdotV / (NdotV+sqrtf(alpha_v2 + (1.f-alpha_v2) * NdotV * NdotV));
      }

      pdfSpec = (D*G1) / (4.f*NdotV);

      // the transmissive lobe reflects on total internal reflection:
      if (isTIR(VdotH, eta_i, eta_t)) {
        const float alpha2 = alpha * alpha;
        D = D_GGX(NdotH, alpha, EPS);
        G1 = 2.f*NdotV / (NdotV+sqrtf(alpha2 + (1.f-alpha2) * NdotV * NdotV));
        pdfTrans = (D*G1) / (4.f*NdotV);
      }
    }
  }

  // calculate transmissive PDF:
  if (NdotL < 0.f) {
    float3 H;
    float VdotH, jacobian;
    if (getRefractionHalfVector(
            lightDir, viewDir, Ns, eta_i, eta_t, H, VdotH, jacobian)) {
      const float alpha2 = alpha * alpha;
      float D = D_GGX(fmaxf(EPS,dot(Ns,H)), alpha, EPS);
      float G1 = 2.f*NdotV / (NdotV+sqrtf(alpha2 + (1.f-alpha2) * NdotV * NdotV));
      pdfTrans = (D*G1 * VdotH) / NdotV * jacobian;
    }
  }
}

VSNRAY_FUNC
inline void pdfGGXVNDF(const float3 &lightDir,
                       const float3 &viewDir,
                       float alpha, float eta_i, float eta_t,
                       const vec3 Ng, const vec3 Ns,
                       const vec3 Ng_unflipped,
                       float &pdfSpec)
{
  // convenience overload, isotropic and w/o transmissive pdf:
  float pdfTrans{0.f};
  float3 T{0.f}, B{0.f};
  pdfGGXVNDF(lightDir,
             viewDir,
             false,
             alpha, alpha, alpha,
             eta_i, eta_t,
             Ng, Ns,
             Ng_unflipped,
             T, B,
             pdfSpec,
             pdfTrans);
}

VSNRAY_FUNC
inline void getAnisotropicBasis(const MaterialValues &mv,
                                const vec3 T, const vec3 B, const vec3 Ns,
                                float3 &anisotropicT, float3 &anisotropicB)
{
  const float2 rotation(cosf(mv.anisotropyRotation), sinf(mv.anisotropyRotation));
  const float2 direction = mat2(rotation.x, rotation.y, -rotation.y, rotation.x)
      * normalize(mv.anisotropyDirection);
  const mat3 TBN(T,B,Ns);
  anisotropicT = normalize(TBN * float3(direction, 0.f));
  anisotropicB = normalize(cross(Ns, anisotropicT));
}

VSNRAY_FUNC
inline vec3 evalMatteMaterial(const MaterialValues &mv,
                              const vec3 Ng, const vec3 Ns,
                              const vec3 Ng_unflipped,
                              const vec3 T, const vec3 B,
                              const vec3 viewDir, const vec3 lightDir,
                              float *pdf = nullptr)
{
  vec3 diffuseBRDF = mv.baseColor * Fd_Lambert();
  if (pdf != nullptr) {
    *pdf = fmaxf(0.f,dot(Ns,lightDir)) * constants::inv_pi<float>();
  }
  return diffuseBRDF;
}

VSNRAY_FUNC
inline vec3 evalPhysicallyBasedMaterial(const MaterialValues &mv,
                                        const vec3 Ng, const vec3 Ns,
                                        const vec3 Ng_unflipped,
                                        const vec3 T, const vec3 B,
                                        const vec3 viewDir, const vec3 lightDir,
                                        float *pdf = nullptr)
{
  const vec3 baseColor = mv.baseColor;
  const float metallic = mv.metallic;
  const float transmission = mv.transmission;
  const float ior = mv.ior;
  const float anisotropyStrength = mv.anisotropyStrength;
  const float clearcoat = mv.clearcoat;
  const vec3 sheenColor = mv.sheenColor;

  const float perceptualRoughness = mapRoughness(mv.roughness);
  const float perceptualClearcoatRoughness = mapRoughness(mv.clearcoatRoughness);
  const float perceptualSheenRoughness = mapRoughness(mv.sheenRoughness);

  const float alpha = perceptualRoughness * perceptualRoughness;
  const float clearcoatAlpha = perceptualClearcoatRoughness * perceptualClearcoatRoughness;
  const float sheenAlpha = perceptualSheenRoughness * perceptualSheenRoughness;

  // anisotropic basis:
  float3 anisotropicT{0.f}, anisotropicB{0.f};
  if (anisotropyStrength > 0.f) {
    getAnisotropicBasis(mv, T, B, Ns, anisotropicT, anisotropicB);
  }

  constexpr float EPS = 1e-14f;
  const vec3 H = normalize(lightDir+viewDir);
  const float NdotV = fabsf(dot(Ns,viewDir)) + EPS;
  const float NdotH = fmaxf(EPS,dot(Ns,H));
  const float NdotL = fmaxf(EPS,dot(Ns,lightDir));
  const float VdotH = fmaxf(EPS,dot(viewDir,H));
  const float LdotH = fmaxf(EPS,dot(lightDir,H));
  const float TdotH = dot(anisotropicT,H);
  const float BdotH = dot(anisotropicB,H);

  // Metallic materials don't reflect diffusely:
  vec3 diffuseColor = lerp_r(baseColor, vec3f(0.f), metallic);

  // Fresnel
  vec3 f0 = lerp_r(vec3(pow2((1.f-ior)/(1.f+ior))), baseColor, metallic);
  // Ng is flipped towards the viewer; opaque surfaces have no inside:
  bool entering = transmission <= 0.f || dot(Ng_unflipped,viewDir) > 0.f;
  float eta_i, eta_t;
  getEtas(ior, entering, eta_i, eta_t);

  vec3 F = transmission > 0.f ? F_Schlick(VdotH, f0, eta_i, eta_t)
                              : F_Schlick(VdotH, f0);

  // Diffuse:
//vec3 diffuseBRDF = (1.f-F) * diffuseColor * Fd_Lambert();
  vec3 diffuseBRDF = (1.f-F) * diffuseColor * Fd_Burley(NdotV, NdotL, LdotH, alpha)
      * (1.f-transmission);
  // what's reflected internally doesn't reach the diffuse layer:
  if (transmission > 0.f && eta_i > eta_t)
    diffuseBRDF *= 1.f-F_Schlick(NdotV, f0, eta_i, eta_t);

  // GGX microfacet distribution
  bool anisotropicSpecular = false;
  float at = alpha, ab = alpha;
  float D = 0.f;
  if (anisotropyStrength > 0.f && length(anisotropicT) > EPS
        && length(anisotropicB) > EPS) {
    anisotropicSpecular = true;
    float aspect = sqrtf(1.f - anisotropyStrength * 0.9f);
    at = max(alpha / aspect, 0.001f);
    ab = max(alpha * aspect, 0.001f);
    D = D_GGX_Anisotropic(NdotH, TdotH, BdotH, at, ab);
  } else {
    D = D_GGX(NdotH, alpha, EPS);
  }

  // Masking-shadowing term integrated (and simplified into) V
  // also allows us to toy with different variants of V
//float V = V_SmithGGX(NdotV, NdotL, alpha);
  float V = V_SmithGGXCorrelated(NdotV, NdotL, alpha);
  vec3 specularBRDF = F * D * V;

  // Clearcoat
  float Fc = 0.f, Frc = 0.f;
  if (clearcoat > 0.f) {
    float Dc = D_GGX(NdotH, clearcoatAlpha, EPS);
    float Vc = V_Kelemen(LdotH, EPS);
    Fc = F_Schlick(LdotH, 0.04f) * clearcoat;
    Frc = (Dc * Vc) * Fc;
  }

  // (Charlie) sheen
  float Ds = 0.f, Es = 0.f;
  vec3 sheenBRDF{0.f};
  if (max_element(sheenColor) > 0.f) {
    float sheenAlphaInv = 1.f/sheenAlpha;
    float cos2h = NdotH * NdotH;
    float sin2h = fmaxf(1.f - cos2h, 0.0078125f);
    Ds = ((2.f + sheenAlphaInv) * powf(sin2h, sheenAlphaInv * 0.5f)
        / (constants::two_pi<float>()));
    float Vs = 1.f / (4.f * (NdotL + NdotV - NdotL * NdotV));
    sheenBRDF = sheenColor * Ds * Vs;
    // estimate directional sheen albedo to attenuate the base layer
    // (energy conservation)
    Es = rgb_to_luminance(sheenColor) * pow5(1-NdotV);
  }

  if (pdf != nullptr) {
    const float fClear = clearcoat * 0.04f;
    const float baseEnergy = 1.f-fClear;

    const float fSheen = rgb_to_luminance(sheenColor);
    const float sheenEnergy = baseEnergy * (1.f-fSheen);

    // the lobe probabilities samplePhysicallyBasedMaterial() picks lobes
    // with; they must not depend on the light direction
    const float fSpec = specularLobeFresnel(
        fmaxf(EPS,dot(Ns,viewDir)), f0, transmission, eta_i, eta_t);
    const float remainingEnergy = sheenEnergy * (1.f-fSpec);

    float wDiff  = rgb_to_luminance(diffuseColor) * remainingEnergy * (1.f-transmission);
    float wSheen = baseEnergy * fSheen;
    float wSpec  = sheenEnergy * fSpec;
    float wTrans = remainingEnergy * transmission * (1.f-metallic);
    float wClear = fClear;
    float wSum   = wDiff + wSpec + wTrans + wClear + wSheen;

    // TODO: CDF sampling if we have multiple lobes
    float pDiff  = wSum > 0.f ? wDiff  / wSum : 0.0f;
    float pSpec  = wSum > 0.f ? wSpec  / wSum : 0.25f;
    float pTrans = wSum > 0.f ? wTrans / wSum : 0.5f;
    float pClear = wSum > 0.f ? wClear / wSum : 0.75f;
    float pSheen = 1.f - pDiff - pSpec - pTrans - pClear;

    float pdfDiff = fmaxf(0.f,dot(Ns,lightDir)) * constants::inv_pi<float>();

    float pdfSpec = 0.f, pdfTrans = 0.f;
    pdfGGXVNDF(lightDir,
               viewDir,
               anisotropicSpecular,
               at, ab, alpha,
               eta_i, eta_t,
               Ng, Ns,
               Ng_unflipped,
               anisotropicT, anisotropicB,
               pdfSpec,
               pdfTrans);

    float pdfClear = 0.f;
    float ceta_i = entering ? 1.0f : 1.5f;
    float ceta_t = entering ? 1.5f : 1.0f;
    if (pClear > 0.f) {
      pdfGGXVNDF(lightDir,
                 viewDir,
                 clearcoatAlpha,
                 ceta_i,
                 ceta_t,
                 Ng, Ns,
                 Ng_unflipped,
                 pdfClear);
    }

    float pdfSheen = dot(Ns,lightDir) > 0.f ? Ds / (4.f * VdotH) : 0.f;

    *pdf = pDiff*pdfDiff + pSpec*pdfSpec + pTrans*pdfTrans + pClear*pdfClear
                + pSheen*pdfSheen;
  }

  // light from the other side only gets here through the transmissive lobe:
  if (transmission > 0.f && dot(Ns,lightDir) < 0.f) {
    float VdotHt = 0.f;
    float btdf = evalGGXTransmission(
        lightDir, viewDir, Ns, alpha, eta_i, eta_t, VdotHt);
    vec3 Ft = F_Schlick(VdotHt, f0, eta_i, eta_t);
    float Fct = F_Schlick(NdotV, 0.04f) * clearcoat;
    return (1.f-Ft) * baseColor * (transmission * (1.f-metallic) * btdf
        * (1.f-Es) * (1.f-Fct));
  }

  // outer layer: clear coat reflects Frc, transmits (1-Fc) into the
  //              clear coat layer, _and_ transmits (1-Fc) back out
  //              after internal reflection (hence, pow2(1-Fc) ! )
  // sheen layer: reflects Es and passes (1-Es) through the base
  // inner layer: receives remaining energy for standard diffuse/specular
  vec3 baseLayer = (diffuseBRDF + specularBRDF) * (1.f - Es);
  vec3 innerLayer = sheenBRDF + baseLayer;
  return innerLayer * pow2(1.f - Fc) + Frc;
}

VSNRAY_FUNC
inline vec3 evalMaterial(const MaterialValues &mv,
                         const vec3 Ng, const vec3 Ns,
                         const vec3 Ng_unflipped,
                         const vec3 T, const vec3 B,
                         const vec3 viewDir, const vec3 lightDir,
                         float *pdf = nullptr)
{
  vec3 materialColor{0.f, 0.f, 0.f};
  if (mv.type == dco::Material::Matte) {
    materialColor = evalMatteMaterial(mv,
                                      Ng, Ns,
                                      Ng_unflipped,
                                      T, B,
                                      viewDir, lightDir,
                                      pdf);
  } else if (mv.type == dco::Material::PhysicallyBased) {
    materialColor = evalPhysicallyBasedMaterial(mv,
                                                Ng, Ns,
                                                Ng_unflipped,
                                                T, B,
                                                viewDir, lightDir,
                                                pdf);
  }
  return materialColor;
}

//=========================================================
// BSDF sampling
//=========================================================

struct BSDFSample
{
  float3 dir;
  float3 f;
  float pdf;
  float cosT;
  bool isSpecular;
  bool isTransmissive; // light can pass through the surface
};

// Heitz 2018: Sampling the GGX Distribution of Visible Normals
VSNRAY_FUNC
inline float3 sampleGGXVNDF(float3 viewDir, // in local coordinates (0,0,1)
                            float alpha_x,
                            float alpha_y,
                            float U1,
                            float U2)
{
  // transforming the view direction to the hemisphere configuration
  float3 Vh = normalize(viewDir*float3(alpha_x,alpha_y,1.f));
  // orthonormal basis (with special case if cross product is zero)
  float lensq = Vh.x*Vh.x + Vh.y*Vh.y;
  float3 T1 = lensq > 0.f ? float3(-Vh.y,Vh.x,0.f)/sqrtf(lensq) : float3(1,0,0);
  float3 T2 = cross(Vh,T1);
  // parameterization of the projected area
  float r = sqrtf(U1);
  float phi = constants::two_pi<float>() * U2;
  float t1 = r * cosf(phi);
  float t2 = r * sinf(phi);
  float s = 0.5f * (1.f + Vh.z);
  t2 = (1.f-s) * sqrtf(fmaxf(0.f,1.f-t1*t1)) + s * t2;
  // reprojection onto hemisphere
  float3 Nh = t1*T1 + t2*T2 + sqrtf(fmaxf(0.f,1.f-t1*t1-t2*t2)) * Vh;
  // transforming the normal back to the ellipsoid configuration
  float3 Ne = normalize(float3(Nh.x*alpha_x,Nh.y*alpha_y,fmaxf(0.f,Nh.z)));
  return Ne;
}

VSNRAY_FUNC
inline BSDFSample samplePhysicallyBasedMaterial(const MaterialValues &mv,
                                                const vec3 Ng, const vec3 Ns,
                                                const vec3 Ng_unflipped,
                                                const vec3 T, const vec3 B,
                                                const vec3 viewDir,
                                                Random &rnd)
{
  const vec3 baseColor = mv.baseColor;
  const float metallic = mv.metallic;
  const float transmission = mv.transmission;
  const float ior = mv.ior;
  const float anisotropyStrength = mv.anisotropyStrength;
  const float clearcoat = mv.clearcoat;
  const vec3 sheenColor = mv.sheenColor;

  const float perceptualRoughness = mapRoughness(mv.roughness);
  const float perceptualClearcoatRoughness = mapRoughness(mv.clearcoatRoughness);
  const float perceptualSheenRoughness = mapRoughness(mv.sheenRoughness);

  const float alpha = perceptualRoughness * perceptualRoughness;
  const float clearcoatAlpha = perceptualClearcoatRoughness * perceptualClearcoatRoughness;
  const float sheenAlpha = perceptualSheenRoughness * perceptualSheenRoughness;

  // anisotropic basis:
  float3 anisotropicT{0.f}, anisotropicB{0.f};
  if (anisotropyStrength > 0.f) {
    getAnisotropicBasis(mv, T, B, Ns, anisotropicT, anisotropicB);
  }

  constexpr float EPS = 1e-14f;
  const float NdotV = fmaxf(EPS,dot(Ns,viewDir));

  // Metallic materials don't reflect diffusely:
  vec3 diffuseColor = lerp_r(baseColor, vec3f(0.f), metallic);

  // Fresnel
  vec3 f0 = lerp_r(vec3(pow2((1.f-ior)/(1.f+ior))), baseColor, metallic);

  // Ng is flipped towards the viewer; opaque surfaces have no inside:
  bool entering = transmission <= 0.f || dot(Ng_unflipped,viewDir) > 0.f;
  float eta_i, eta_t;
  getEtas(ior, entering, eta_i, eta_t);

  BSDFSample result;

  const float fClear = clearcoat * 0.04f;
  const float baseEnergy = 1.f-fClear;

  const float fSheen = rgb_to_luminance(sheenColor);
  const float sheenEnergy = baseEnergy * (1.f-fSheen);

  const float fSpec = specularLobeFresnel(NdotV, f0, transmission, eta_i, eta_t);
  const float remainingEnergy = sheenEnergy * (1.f-fSpec);

  float wDiff  = rgb_to_luminance(diffuseColor) * remainingEnergy * (1.f-transmission);
  float wSheen = baseEnergy * fSheen;
  float wSpec  = sheenEnergy * fSpec;
  float wTrans = remainingEnergy * transmission * (1.f-metallic);
  float wClear = fClear;
  float wSum   = wDiff + wSpec + wTrans + wClear + wSheen;

  // TODO: CDF sampling if we have multiple lobes
  float pDiff  = wSum > 0.f ? wDiff  / wSum : 0.0f;
  float pSpec  = wSum > 0.f ? wSpec  / wSum : 0.25f;
  float pTrans = wSum > 0.f ? wTrans / wSum : 0.5f;
  float pClear = wSum > 0.f ? wClear / wSum : 0.75f;
  float pSheen = 1.f - pDiff - pSpec - pTrans - pClear;

  auto w = faceforward(Ns, viewDir, Ng);
  auto v = fabsf(w.x) > fabsf(w.y) ? normalize(vec3(-w.z,0.f,w.x))
                                   : normalize(vec3(0.f,w.z,-w.y));
  auto u = cross(v,w);

  float lobe = rnd();

  // transform viewDir into local coordinate system
  mat3 basis(u,v,w);
  float3 V = transpose(basis)*viewDir;

  bool anisotropicSpecular = false;
  float at = alpha, ab = alpha;
  if (anisotropyStrength > 0.f && length(anisotropicT) > EPS
        && length(anisotropicB) > EPS) {
    anisotropicSpecular = true;
    float aspect = sqrtf(1.f - anisotropyStrength * 0.9f);
    at = max(alpha / aspect, 0.001f);
    ab = max(alpha * aspect, 0.001f);
  }

  result.isSpecular = false;
  result.isTransmissive = transmission > 0.f;
  bool refracted = false;
  float pdfSheen = 0.f;
  if (lobe < pDiff) {
    auto sp = cosine_sample_hemisphere(rnd(),rnd());
    result.dir = normalize(sp.x*u+sp.y*v+sp.z*w);
  } else if (lobe < pDiff + pSpec) {
    // GGX sampling (Heitz 2018):
    float3 Ne = sampleGGXVNDF(V,at,ab,rnd(),rnd());
    // reflect along the microfacet normal transformed back to global space:
    result.dir = reflect(viewDir,basis*Ne);
  } else if (lobe < pDiff + pSpec + pTrans) {
    float3 Ne = sampleGGXVNDF(V,alpha,alpha,rnd(),rnd());
    if (dot(V,Ne) < 0.f) Ne = -Ne;
    result.dir = refract(viewDir,basis*Ne,eta_i/eta_t);
    refracted = length(result.dir) >= 1e-4f;
    if (!refracted) { // TIR
      result.dir = reflect(viewDir,basis*Ne);
    }
  } else if (lobe < pDiff + pSpec + pTrans + pSheen) {
    float e = sheenAlpha / (1.f + 2.f * sheenAlpha);
    float sint = powf(rnd(), e);
    float cost = sqrtf(fmaxf(0.f, 1.f-sint*sint));
    float phi  = constants::two_pi<float>() * rnd();
    float3 H(sint * cosf(phi),
             sint * sinf(phi),
             cost);
    // in local (0,0,1) coordinates:
    float3 L = 2.f * dot(V,H) * H-V;
    float NdotL = L.z;
    float NdotV = V.z;
    if (NdotL <= 0.f || NdotV <= 0.f) {
      result.dir = float3(0.f);
    } else {
      result.dir = basis*L;
      float VdotH = fmaxf(EPS,dot(V,H));
      float invSheenAlpha = 1.f/sheenAlpha;
      float D
          = (2.f+invSheenAlpha) / constants::two_pi<float>() * powf(sint,invSheenAlpha);
      pdfSheen = D / (4.f * VdotH);
    }
  } else {
    float3 Ne = sampleGGXVNDF(V,clearcoatAlpha,clearcoatAlpha,rnd(),rnd());
    result.dir = reflect(viewDir,basis*Ne);
  }

  float pdfDiff = fmaxf(0.f,dot(Ns,result.dir)) * constants::inv_pi<float>();

  float pdfSpec = 0.f, pdfTrans = 0.f;
  pdfGGXVNDF(result.dir,
             viewDir,
             anisotropicSpecular,
             at, ab, alpha,
             eta_i, eta_t,
             Ng, Ns,
             Ng_unflipped,
             anisotropicT, anisotropicB,
             pdfSpec,
             pdfTrans);

  float pdfClear = 0.f;
  float ceta_i = entering ? 1.0f : 1.5f;
  float ceta_t = entering ? 1.5f : 1.0f;
  if (pClear > 0.f) {
    pdfGGXVNDF(result.dir,
               viewDir,
               clearcoatAlpha,
               ceta_i,
               ceta_t,
               Ng, Ns,
               Ng_unflipped,
               pdfClear);
  }

  result.pdf = pDiff*pdfDiff + pSpec*pdfSpec + pTrans*pdfTrans + pClear*pdfClear
                + pSheen*pdfSheen;

  result.f = evalPhysicallyBasedMaterial(mv,
                                         Ng, Ns,
                                         Ng_unflipped,
                                         T, B,
                                         viewDir, result.dir);

  if (result.isTransmissive) {
    const float NdotL = dot(Ns,result.dir);
    result.cosT = fabsf(NdotL);
    // reflected below, or refracted above the surface:
    if (refracted != (NdotL < 0.f)) result.pdf = 0.f;
  } else {
    result.cosT = fmaxf(0.f,dot(Ns,result.dir));
  }

  return result;
}

VSNRAY_FUNC
inline BSDFSample sampleMaterial(const MaterialValues &mv,
                                 const vec3 Ng, const vec3 Ns,
                                 const vec3 Ng_unflipped,
                                 const vec3 T, const vec3 B,
                                 const vec3 viewDir,
                                 Random &rnd)
{
  BSDFSample result;
  result.isSpecular = false;
  result.isTransmissive = false;
  if (mv.type == dco::Material::Matte) {
    auto w = faceforward(Ns, viewDir, Ng);
    auto v = fabsf(w.x) > fabsf(w.y) ? normalize(vec3(-w.z,0.f,w.x))
                                     : normalize(vec3(0.f,w.z,-w.y));
    auto u = cross(v,w);
    auto sp = cosine_sample_hemisphere(rnd(), rnd());
    result.dir = normalize(sp.x*u+sp.y*v+sp.z*w);
    result.pdf = fmaxf(0.f,dot(Ns,result.dir)) * constants::inv_pi<float>();
    result.f = evalMatteMaterial(mv,
                                 Ng, Ns,
                                 Ng_unflipped,
                                 T, B,
                                 viewDir,
                                 result.dir);
    result.cosT = fmaxf(0.f,dot(Ns,result.dir));
  } else if (mv.type == dco::Material::PhysicallyBased) {
    result = samplePhysicallyBasedMaterial(mv,
                                           Ng, Ns,
                                           Ng_unflipped,
                                           T, B,
                                           viewDir,
                                           rnd);
  }

  return result;
}

//=========================================================
// Light sampling
//=========================================================

using LightSample = dco::LightSample;

VSNRAY_FUNC
#ifdef __HIP_DEVICE_COMPILE__
// Out of line, this is a leaf function large enough to need long branches,
// and the AMDGPU backend may expand those through s[30:31], the return
// address, without saving it, so the function never returns.
VSNRAY_FORCE_INLINE
#else
inline
#endif
LightSample sampleLight(const DeviceObjectRegistry &onDevice,
                        const dco::LightRef &lightRef,
                        vec3f hitPos, Random &rnd)
{
  dco::Light light = onDevice.lights[lightRef.lightID];

  mat4 xfm = mat4::identity();
  if (dco::validHandle(lightRef.instID))
    xfm = onDevice.instances[lightRef.instID].xfms[0];

  LightSample result;
  if (light.type == dco::Light::Point) {
    float4 pos(light.asPoint.position,1.f);
    pos = xfm * pos;
    light.asPoint.position = pos.xyz();
    result = light.asPoint.sample(hitPos, rnd);
  } else if (light.type == dco::Light::Quad) {
    float4 v1(light.asQuad.geometry().v1, 1.f);
    float3 e1 = light.asQuad.geometry().e1;
    float3 e2 = light.asQuad.geometry().e2;
    v1 = xfm * v1;
    mat3 LU = top_left(xfm);
    e1 = LU * e1;
    e2 = LU * e2;
    light.asQuad.geometry().v1 = v1.xyz();
    light.asQuad.geometry().e1 = e1;
    light.asQuad.geometry().e2 = e2;
    result = light.asQuad.sample(hitPos, rnd);
  } else if (light.type == dco::Light::Directional) {
    float3 dir = light.asDirectional.direction();
    mat3 LU = top_left(xfm);
    light.asDirectional.set_direction(LU * dir);
    result = light.asDirectional.sample(hitPos, rnd);
  } else if (light.type == dco::Light::Spot) {
    float4 pos(light.asSpot.position, 1.f);
    float3 dir = light.asSpot.direction;
    pos = xfm * pos;
    mat3 LU = top_left(xfm);
    light.asSpot.position = pos.xyz();
    light.asSpot.direction = LU * dir;
    result = light.asSpot.sample(hitPos, rnd);
  } else if (light.type == dco::Light::HDRI) {
    result = light.asHDRI.sample(hitPos, rnd);
    // TODO: xfm
  } else if (light.type == dco::Light::Geometry) {
    // implement this here b/c of circular dependency on struct
    // DeviceObjectRegistry, and on getEmission():
    const dco::Geometry &geom = onDevice.geometries[light.asGeometry.geomID];
    const dco::Material &mat = onDevice.materials[light.asGeometry.matID];

    unsigned primID = uniformSampleOneLight(rnd, geom.primitives.len);

    float3 samplePos, Ng;
    float2 uv{0.f};
    float A_prim;

    if (geom.type == dco::Geometry::Triangle) {
      auto triangle = geom.as<dco::Triangle>(primID);
      float3 v1 = (xfm * float4(triangle.v1,1.f)).xyz();
      float3 v2 = (xfm * float4(triangle.v1+triangle.e1,1.f)).xyz();
      float3 v3 = (xfm * float4(triangle.v1+triangle.e2,1.f)).xyz();
      float3 e1 = v2-v1;
      float3 e2 = v3-v1;

      float u1 = rnd(), u2 = rnd();
      uv.x = 1.f - sqrtf(u1);
      uv.y = u2 * sqrtf(u1);
      samplePos = (1.f - uv.x - uv.y) * v1 + uv.x * v2 + uv.y * v3;
      Ng = normalize(cross(e1,e2));
      A_prim = area(dco::Triangle(v1,e1,e2));
    }
    else if (geom.type == dco::Geometry::Sphere) {
      auto sphere = geom.as<dco::Sphere>(primID);
      float3 center = (xfm * float4(sphere.center,1.f)).xyz();
      // TODO: transform
      float u1 = rnd(), u2 = rnd();
      float3 unitPos = uniform_sample_sphere(u1,u2);
      uv = toUV(unitPos);
      samplePos = center + sphere.radius * unitPos;
      Ng = unitPos;
      A_prim = area(sphere);
    }
    else {
      result.dir = float3(0,0,0);
      result.Nl = float3(0,0,0);
      result.pdf = 0.f;
      result.dist = 0.f;
      return result;
    }

    result.dir = samplePos - hitPos;
    result.Nl = Ng;
    result.dist = length(result.dir);

    dco::AttributeRec attribs = getAttributes(geom,
                                              nullptr, // no instance
                                              samplePos,
                                              float3{}, // TODO: worldNormal
                                              float3{}, // TODO: objectPos
                                              Ng,
                                              primID,
                                              uv);

    float3 L = normalize(result.dir);
    float LdotNl = fabsf(dot(-L,Ng));
    float ld2 = result.dist*result.dist;
    result.pdf = LdotNl > 1e-12f ? (1.f / geom.primitives.len / A_prim) * (ld2 / LdotNl) : 0.f;
    result.Le = getEmission(mat, onDevice, attribs, samplePos, primID);
  }

  return result;
}

VSNRAY_FUNC
inline Ray clipRay(Ray ray, const float4 *clipPlanes, unsigned numClipPlanes)
{
  for (unsigned i=0; i<numClipPlanes; ++i) {
    float3 N(clipPlanes[i].xyz());
    float D(clipPlanes[i].w);
    float s = dot(N,ray.dir);
    if (s != 0.f) {
      float t = (D-dot(N,ray.ori))/s;
      if (s < 0.f) ray.tmin = fmaxf(ray.tmin,t);
      else         ray.tmax = fminf(ray.tmax,t);
    }
  }
  return ray;
}

struct HitRecLight
{
  bool hit{false};
  float t{FLT_MAX};
  unsigned lightID{UINT_MAX};
};

// Passes transparent surfaces at random, by their opacity. With blend, stops at
// the first semi-transparent one and returns its opacity, otherwise returns 1
template <bool EvalOpacity>
VSNRAY_FUNC
inline hit_record<Ray, primitive<unsigned>> intersectSurfaces(
    Ray ray, const DeviceObjectRegistry &onDevice,
    Random &rng, unsigned worldID,
    bool shadow,
    bool passTransmissive,
    float3 &transmittance,
    bool blend,
    float &blendOpacity)
{
  blendOpacity = 1.f;
  // Shadow rays stop at the first hit they find, which need not be the
  // closest. That's only correct for opaque hits: skipping a transparent one
  // would skip the surfaces before it, too.
  bool anyHit = shadow;
  // Optical depth of the media the ray passes through; adds the distance to
  // where it leaves, subtracts the distance to where it enters, so also works
  // if it starts inside
  float3 tau{0.f};
  const float tstart = ray.tmin;
  auto hr = intersectSurfaces(ray, onDevice.TLSs[worldID], anyHit);
  while (EvalOpacity) {
    if (!hr.hit) break;

    float2 uv{hr.u, hr.v};
    const dco::Instance &inst = onDevice.instances[hr.inst_id];
    const dco::Group &group = onDevice.groups[inst.groupID];
    const dco::Geometry &geom = onDevice.geometries[group.geoms[hr.geom_id]];
    const dco::Material &mat = onDevice.materials[group.materials[hr.geom_id]];

    // Opaque: no need to evaluate attributes and samplers
    if (mat.isOpaque() && !(passTransmissive && mat.isTransmissive())) break;

    dco::AttributeRec attribs = getAttributes(geom,
                                              &inst,
                                              float3{}, // TODO: worldPos
                                              float3{}, // TODO: worldNormal
                                              float3{}, // TODO: objectPos
                                              float3{}, // TODO: objectNormal
                                              hr.prim_id,
                                              uv);

    float opacity
        = getOpacity(mat, onDevice, attribs, hr.isect_pos, hr.prim_id);

    // Let light through transmissive surfaces, without refracting it:
    float3 surfaceTr{0.f};
    if (passTransmissive && mat.isTransmissive()) {
      float transmission
          = getTransmission(mat, onDevice, attribs, hr.isect_pos, hr.prim_id);
      if (transmission > 0.f) {
        const float ior = getIOR(mat);
        surfaceTr = getColor(mat, onDevice, attribs, hr.isect_pos, hr.prim_id).xyz()
            * (transmission * (1.f - pow2((1.f-ior)/(1.f+ior))));
      }
    }
    const bool passes = max_element(surfaceTr) > 0.f;

    if (anyHit && (opacity < 1.f || passes)) {
      // Transparent: trace again, now for the closest hit
      anyHit = false;
      hr = intersectSurfaces(ray, onDevice.TLSs[worldID], anyHit);
      continue;
    }

    if (blend && opacity > 0.f && opacity < 1.f) {
      blendOpacity = opacity;
      break;
    }

    float r = rng();
    if (r > opacity || passes) {
      if (r <= opacity) transmittance *= surfaceTr;
      if (passes) {
        const float3 absorption = getAbsorption(mat);
        if (max_element(absorption) > 0.f) {
          float3 gn{0.f}, sn{0.f};
          getNormals(geom, hr.prim_id, hr.isect_pos, uv, gn, sn);
          gn = getNormalTransform(inst, ray) * gn;
          const float dist = (hr.t - tstart) * length(ray.dir);
          tau += absorption * (dot(gn,ray.dir) > 0.f ? dist : -dist);
        }
      }
      const float3 hitPos = ray.ori + hr.t * ray.dir;
      const float eps = epsilonFrom(hitPos, ray.dir, hr.t);
      ray.tmin = hr.t + eps;
      hr = intersectSurfaces(ray, onDevice.TLSs[worldID], anyHit);
    } else {
      break;
    }
  }
  if (max_element(tau) > 0.f) transmittance *= beerLambert(tau);
  return hr;
}

VSNRAY_FUNC
inline dco::HitRecordVolume sampleFreeFlightDistanceAllVolumes(
    Ray ray, unsigned worldID, const DeviceObjectRegistry &onDevice, Random &rng) {

  ray.prd = &rng;
  return intersectVolumes(ray, onDevice.TLSs[worldID]);
}


VSNRAY_FUNC
inline dco::Light getLight(const dco::LightRef *lightRefs, unsigned lightID,
    const DeviceObjectRegistry &onDevice)
{
  mat4 xfm = mat4::identity();
  if (dco::validHandle(lightRefs[lightID].instID))
    xfm = onDevice.instances[lightRefs[lightID].instID].xfms[0];
  return xfmLight(onDevice.lights[lightRefs[lightID].lightID], xfm);
}

// Importance of a node of the light BVH for a position
VSNRAY_FUNC
inline float lightImportance(
    const dco::LightAccel &accel, unsigned nodeID, const float3 &pos)
{
  const dco::LightCluster &cluster = accel.clusters[nodeID];
  // mean squared distance to the lights
  const float d2 = norm2(cluster.position-pos) + cluster.variance;
  return max_element(cluster.intensity) / fmaxf(d2, 1e-12f);
}

// Probability to descend to the first of two siblings in the light BVH
VSNRAY_FUNC
inline float firstChildPDF(
    const dco::LightAccel &accel, unsigned firstChild, const float3 &pos)
{
  const float a = lightImportance(accel, firstChild, pos);
  const float b = lightImportance(accel, firstChild+1, pos);
  return a+b > 0.f ? a/(a+b) : .5f;
}

// Picks a light by its importance for the position, where each light at
// infinity has the same probability as all others together. Without the light
// BVH, all lights have the same probability. Returns the index into allLights,
// or ~0u
VSNRAY_FUNC
inline unsigned pickLight(
    const dco::World &world, bool useLightBVH, const float3 &pos, Random &rnd,
    float &pdf)
{
  const dco::LightAccel &accel = world.lightAccel;

  if (!useLightBVH) {
    pdf = 1.f/world.numLights;
    return world.numLights > 0 ? uniformSampleOneLight(rnd, world.numLights) : ~0u;
  }

  pdf = 1.f/(accel.numInfiniteLights+1);
  const unsigned i = uniformSampleOneLight(rnd, accel.numInfiniteLights+1);
  if (i < accel.numInfiniteLights)
    return accel.infiniteLights[i];

  unsigned nodeID = 0;
  while (accel.bvh.node(nodeID).is_inner()) {
    nodeID = accel.bvh.node(nodeID).get_child(0);
    const float p = firstChildPDF(accel, nodeID, pos);
    if (rnd() < p) {
      pdf *= p;
    } else {
      pdf *= 1.f-p;
      nodeID++;
    }
  }
  return accel.bvh.primitive(accel.bvh.node(nodeID).get_first_primitive()).lightID;
}

// The probability that pickLight() picks the light
VSNRAY_FUNC
inline float pickLightPDF(
    const dco::World &world, bool useLightBVH, unsigned lightID, const float3 &pos)
{
  const dco::LightAccel &accel = world.lightAccel;

  if (!useLightBVH)
    return 1.f/world.numLights;

  float pdf = 1.f/(accel.numInfiniteLights+1);

  unsigned nodeID = world.allLights[lightID].nodeID;
  if (!dco::validHandle(nodeID)) // at infinity
    return pdf;

  while (nodeID != 0) {
    const unsigned parent = accel.clusters[nodeID].parent;
    const unsigned firstChild = accel.bvh.node(parent).get_child(0);
    const float p = firstChildPDF(accel, firstChild, pos);
    pdf *= nodeID == firstChild ? p : 1.f-p;
    nodeID = parent;
  }
  return pdf;
}

// If the lights below a node of the light BVH can be shaded as one point light,
// for positions in the box
VSNRAY_FUNC
inline bool canMergeLights(
    const dco::LightAccel &accel, unsigned nodeID, const aabb &box)
{
  const dco::LightCluster &cluster = accel.clusters[nodeID];
  if (cluster.hasSpot)
    return false;

  // The lights must be close together compared to their distance, and none of
  // them much closer to the box than their center
  const aabb bounds = accel.bvh.node(nodeID).get_bounds();
  const float3 gap = max(float3(0.f), max(bounds.min-box.max, box.min-bounds.max));
  const float3 closest = clamp(cluster.position, box.min, box.max);
  const float d2 = norm2(cluster.position-closest);
  return cluster.variance < .01f*d2 && norm2(gap) > .25f*d2;
}

// The lights below a node of the light BVH as one point light
VSNRAY_FUNC
inline LightSample mergeLights(const dco::LightCluster &cluster, const float3 &pos)
{
  LightSample ls;
  ls.dir = cluster.position-pos;
  ls.dist = length(ls.dir);
  // close to large lights, the distance is as good as the light's size
  const float d2 = fmaxf(norm2(ls.dir), cluster.variance);
  ls.Le = cluster.intensity
      * sqrtf(dot(ls.dir, cluster.falloff*ls.dir)) / (d2*ls.dist);
  ls.pdf = 1.f;
  return ls;
}

// Like sampleLight(), but without noise: area lights only have one sample, at
// their center. HDRIs don't count as lights
VSNRAY_FUNC
inline LightSample lightCenterSample(const DeviceObjectRegistry &onDevice,
    const dco::World &world, unsigned lightID, const float3 &pos)
{
  const dco::LightRef &lightRef = world.allLights[lightID];
  const dco::Light::Type type = onDevice.lights[lightRef.lightID].type;

  LightSample ls{};
  if (type == dco::Light::Spot) {
    auto center = []() { return .5f; };
    ls = getLight(world.allLights, lightID, onDevice).asSpot.sample(pos, center);
  } else if (type == dco::Light::Directional) {
    const dco::Light light = getLight(world.allLights, lightID, onDevice);
    ls.dir = light.asDirectional.direction();
    ls.dist = FLT_MAX;
    ls.Le = light.asDirectional.intensity(pos);
    ls.pdf = 1.f;
  } else if (dco::validHandle(lightRef.nodeID)) {
    ls = mergeLights(world.lightAccel.clusters[lightRef.nodeID], pos);
  }
  return ls;
}

// Fills the tile with the lights for positions inside its bounds
VSNRAY_FUNC
inline void gatherLights(const dco::World &world, dco::LightTile &tile)
{
  const dco::LightAccel &accel = world.lightAccel;
  unsigned n = 0;
  for (; n<accel.numInfiniteLights && n<dco::LightTile::MaxLights; ++n)
    tile.lights[n] = accel.infiniteLights[n];

  unsigned nodeID = 0;
  do {
    const bvh_node &node = accel.bvh.node(nodeID);
    const bool isLeaf = node.is_leaf();
    if (!isLeaf && !canMergeLights(accel, nodeID, tile.bounds)) {
      nodeID = node.get_child(0);
      continue;
    }
    if (n == dco::LightTile::MaxLights) {
      tile.bounds.invalidate();
      break;
    }
    tile.lights[n++] = isLeaf
        ? accel.bvh.primitive(node.get_first_primitive()).lightID
        : nodeID | dco::LightTile::NodeBit;
    nodeID = accel.clusters[nodeID].next;
  } while (nodeID != 0);
  tile.numLights = n;
}

// Calls func(LightSample) for all lights, without noise; if mergeNodes is set,
// distant groups of lights count as one. The tile is optional
template <typename Func>
VSNRAY_FUNC
inline void forEachLight(const DeviceObjectRegistry &onDevice,
    const dco::World &world, bool mergeNodes, const dco::LightTile *tile,
    const float3 &pos, Func func)
{
  const dco::LightAccel &accel = world.lightAccel;

  if (tile && tile->bounds.contains(pos)) {
    for (unsigned i=0; i<tile->numLights; ++i) {
      const unsigned id = tile->lights[i];
      func(id & dco::LightTile::NodeBit
          ? mergeLights(accel.clusters[id & ~dco::LightTile::NodeBit], pos)
          : lightCenterSample(onDevice, world, id, pos));
    }
    return;
  }

  if (!mergeNodes || !accel.isValid()) {
    for (unsigned lightID=0; lightID<world.numLights; ++lightID)
      func(lightCenterSample(onDevice, world, lightID, pos));
    return;
  }

  unsigned i = 0, nodeID = 0;
  bool done = false;
  while (!done) {
    LightSample ls;
    unsigned lightID = ~0u;
    if (i < accel.numInfiniteLights) {
      lightID = accel.infiniteLights[i++];
    } else {
      const bvh_node &node = accel.bvh.node(nodeID);
      const dco::LightCluster &cluster = accel.clusters[nodeID];
      if (node.is_leaf()) {
        lightID = accel.bvh.primitive(node.get_first_primitive()).lightID;
      } else if (canMergeLights(accel, nodeID, aabb(pos,pos))) {
        ls = mergeLights(cluster, pos);
      } else {
        nodeID = node.get_child(0);
        continue;
      }
      nodeID = cluster.next;
      done = nodeID == 0;
    }

    if (dco::validHandle(lightID))
      ls = lightCenterSample(onDevice, world, lightID, pos);

    func(ls);
  }
}

VSNRAY_FUNC
inline HitRecLight intersectLights(const Ray &ray, unsigned worldID,
    const DeviceObjectRegistry &onDevice, unsigned bounceID)
{
  HitRecLight hr;
  const dco::World &world = onDevice.worlds[worldID];
  bool lightVisible = false;
  for (unsigned i=0; i<world.numHittableLights; ++i) {
    const unsigned lightID = world.hittableLights[i];
    // skip invisible lights before transforming them
    if (bounceID == 0
        && !onDevice.lights[world.allLights[lightID].lightID].visible)
      continue;
    const dco::Light &light = getLight(world.allLights, lightID, onDevice);
    if (light.type == dco::Light::HDRI) {
      HitRecLight hrl = {};
      hrl.hit = true;
      hrl.t = FLT_MAX;
      lightVisible = light.visible;
      if (hrl.hit && hrl.t < hr.t
          || !hr.hit
          // if we have more than one HDRI, we have to pick an arbitrary
          // one but prefer visible over invisible lights:
          || (hrl.t == hr.t &&  (light.visible && !lightVisible))) {
        hr.hit = true;
        hr.t = FLT_MAX;
        hr.lightID = lightID;
      }
    } else if (light.type == dco::Light::Quad) {
      auto hrl = intersect(ray, light.asQuad.geometry());
      float3 Nl = get_normal(hrl,light.asQuad.geometry());
      if (light.asQuad.side == dco::Light::Front && dot(Nl,ray.dir) > 0.f) continue;
      if (light.asQuad.side == dco::Light::Back && dot(Nl,ray.dir) < 0.f) continue;
      if (hrl.hit && hrl.t < hr.t) {
        hr.hit = true;
        hr.t = hrl.t;
        lightVisible = light.visible;
        hr.lightID = lightID;
      }
    } else if (light.type == dco::Light::Point) {
      if (light.asPoint.radius < FLT_MIN) continue; // delta light
      basic_sphere<float> sph(light.asPoint.position,light.asPoint.radius);
      auto hrl = intersect(ray, sph);
      if (hrl.hit && hrl.t < hr.t) {
        hr.hit = true;
        hr.t = hrl.t;
        lightVisible = light.visible;
        hr.lightID = lightID;
      }
    }
  }
  return hr;
}

//=========================================================
// Main closest intersection function
//=========================================================

struct HitRec
{
  enum Type { Surface, Volume, Light, None, } type;
  float t;
  float3 localHitPos;
  unsigned primID;
  unsigned objID;
  unsigned instID;
  union {
    struct {
      float u, v;
      float opacity; // 1, unless the surface is to be blended
    } asSurface;
    struct {
      float3 albedo;
    } asVolume;
    struct {
    } asLight;
  };

  VSNRAY_FUNC inline bool hit() const
  { return type != None; }
};

// With passTransmissive, transmissive surfaces don't count as hits but
// attenuate transmittance
VSNRAY_FUNC
inline HitRec intersectAll(
    const Ray &ray, unsigned worldID,  const DeviceObjectRegistry &onDevice,
    Random &rng, unsigned bounceID, bool shadow,
    bool passTransmissive, float3 &transmittance, bool blend)
{
  const dco::World &world = onDevice.worlds[worldID];

  hit_record<Ray, primitive<unsigned>> surface;
  HitRecLight light;
  dco::HitRecordVolume volume;
  float opacity{1.f};

  if (world.numSurfaces)
    surface = intersectSurfaces<1>(
        ray, onDevice, rng, worldID, shadow, passTransmissive, transmittance,
        blend, opacity);
  if (world.numLights)
    light = intersectLights(ray, worldID, onDevice, bounceID/*, shadow*/);
  if (world.numVolumes)
    volume = sampleFreeFlightDistanceAllVolumes(ray, worldID, onDevice, rng/*, shadow*/);

  HitRec hr;
  // light-hit takes precedence over surface and volume (<=)
  if (light.hit && (!surface.hit || light.t <= surface.t)
              && (!volume.hit || light.t <= volume.t)) {
    hr.type             = HitRec::Light;
    hr.t                = light.t;
    hr.localHitPos      = {}; // (TODO)
    hr.primID           = 0u; // (TODO)
    hr.objID            = light.lightID;
    hr.instID           = UINT_MAX; // (TODO)
  } else if (volume.hit && (!surface.hit || volume.t < surface.t)
              && (!light.hit || volume.t < light.t)) {
    hr.type             = HitRec::Volume;
    hr.t                = volume.t;
    hr.localHitPos      = volume.isect_pos;
    hr.primID           = volume.primID;
    hr.objID            = volume.localID;
    hr.instID           = volume.instID;
    hr.asVolume.albedo  = volume.albedo;
  } else if (surface.hit) {
    hr.type             = HitRec::Surface;
    hr.t                = surface.t;
    hr.localHitPos      = surface.isect_pos;
    hr.primID           = surface.prim_id;
    hr.objID            = surface.geom_id;
    hr.instID           = surface.inst_id;
    hr.asSurface.u      = surface.u;
    hr.asSurface.v      = surface.v;
    hr.asSurface.opacity = opacity;
  } else {
    hr.type             = HitRec::None;
  }

  return hr;
}


inline  VSNRAY_FUNC vec4f over(const vec4f &A, const vec4f &B)
{
  return A + (1.f-A.w)*B;
}

inline VSNRAY_FUNC vec3f hue_to_rgb(float hue)
{
  float s = saturate( hue ) * 6.0f;
  float r = saturate( fabsf(s - 3.f) - 1.0f );
  float g = saturate( 2.0f - fabsf(s - 2.0f) );
  float b = saturate( 2.0f - fabsf(s - 4.0f) );
  return vec3f(r, g, b); 
}
  
inline VSNRAY_FUNC vec3f temperature_to_rgb(float t)
{
  float K = 4.0f / 6.0f;
  float h = K - K * t;
  float v = .5f + 0.5f * t;    return v * hue_to_rgb(h);
}
  
                                  
inline VSNRAY_FUNC
vec3f heatMap(float t)
{
#if 1
  return temperature_to_rgb(t);
#else
  if (t < .25f) return lerp_r(vec3f(0.f,1.f,0.f),vec3f(0.f,1.f,1.f),(t-0.f)/.25f);
  if (t < .5f)  return lerp_r(vec3f(0.f,1.f,1.f),vec3f(0.f,0.f,1.f),(t-.25f)/.25f);
  if (t < .75f) return lerp_r(vec3f(0.f,0.f,1.f),vec3f(1.f,1.f,1.f),(t-.5f)/.25f);
  if (t < 1.f)  return lerp_r(vec3f(1.f,1.f,1.f),vec3f(1.f,0.f,0.f),(t-.75f)/.25f);
  return vec3f(1.f,0.f,0.f);
#endif
}
  
VSNRAY_FUNC
inline void print(const float3 &v)
{
  printf("float3: (%f,%f,%f)\n", v.x, v.y, v.z);
}

VSNRAY_FUNC
inline void print(const aabb &box)
{
  printf("aabb: [min: (%f,%f,%f), max: (%f,%f,%f)]\n",
      box.min.x, box.min.y, box.min.z, box.max.x, box.max.y, box.max.z);
}

VSNRAY_FUNC
inline void print(const Ray &ray)
{
  printf("ray: [ori: (%f,%f,%f), dir: (%f,%f,%f), tmin: %f, tmax: %f, mask: %u]\n",
      ray.ori.x, ray.ori.y, ray.ori.z, ray.dir.x, ray.dir.y, ray.dir.z,
      ray.tmin, ray.tmax, ray.intersectionMask);
}

VSNRAY_FUNC
inline void printExact(const Ray &ray)
{
  unsigned orix = *(unsigned *)&ray.ori.x;
  unsigned oriy = *(unsigned *)&ray.ori.y;
  unsigned oriz = *(unsigned *)&ray.ori.z;
  unsigned dirx = *(unsigned *)&ray.dir.x;
  unsigned diry = *(unsigned *)&ray.dir.y;
  unsigned dirz = *(unsigned *)&ray.dir.z;
  unsigned tmin = *(unsigned *)&ray.tmin;
  unsigned tmax = *(unsigned *)&ray.tmax;
  printf("ray: [ori: (%x,%x,%x), dir: (%x,%x,%x), tmin: %x, tmax: %x, mask: %x]\n",
      orix, oriy, oriz, dirx, diry, dirz, tmin, tmax, ray.intersectionMask);
}
} // visionaray
