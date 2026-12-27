// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

// std
#include <algorithm>
#include <random>
#include <thread>
// ours
#include "dco/Camera.h"
#include "dco/Frame.h"
#include "Frame.h"
#include "for_each.h"

namespace visionaray {

// Helpers ////////////////////////////////////////////////////////////////////

template<typename Array>
void *mapHostDeviceArray(Array &arr, bool onDevice=false)
{
#if defined(WITH_CUDA) || defined(WITH_HIP)
  if (!onDevice) {
    arr.unmapDevice();
    return (void *)arr.hostPtr();
  } else {
    return arr.devicePtr();
  }
#else
  return arr.devicePtr();
#endif
}

// Frame definitions //////////////////////////////////////////////////////////

Frame::Frame(VisionarayGlobalState *s)
  : helium::BaseFrame(s),
    taa{false, s, s, s, s, s, s, s, s, s}
{
  vframe = dco::createFrame();
  vframe.frameID = deviceState()->dcos.frames.alloc(vframe);
#ifdef WITH_CUDA
  CUDA_SAFE_CALL(cudaStreamCreate(&taa.stream));

  CUDA_SAFE_CALL(cudaEventCreate(&m_eventStart));
  CUDA_SAFE_CALL(cudaEventCreate(&m_eventStop));

  CUDA_SAFE_CALL(cudaEventRecord(m_eventStart,
                                 deviceState()->syncContext->renderingStream));
  CUDA_SAFE_CALL(cudaEventRecord(m_eventStop,
                                 deviceState()->syncContext->renderingStream));
#elif defined(WITH_HIP)
  HIP_SAFE_CALL(hipStreamCreate(&taa.stream));

  HIP_SAFE_CALL(hipEventCreate(&m_eventStart));
  HIP_SAFE_CALL(hipEventCreate(&m_eventStop));

  HIP_SAFE_CALL(hipEventRecord(m_eventStart,
                               deviceState()->syncContext->renderingStream));
  HIP_SAFE_CALL(hipEventRecord(m_eventStop,
                               deviceState()->syncContext->renderingStream));
#else
  m_eventStart = std::chrono::steady_clock::now();
  m_eventStop = std::chrono::steady_clock::now();
#endif
}

Frame::~Frame()
{
  wait();
#ifdef WITH_CUDA
  CUDA_SAFE_CALL(cudaStreamDestroy(taa.stream));

  CUDA_SAFE_CALL(cudaEventDestroy(m_eventStart));
  CUDA_SAFE_CALL(cudaEventDestroy(m_eventStop));
#elif defined(WITH_HIP)
  HIP_SAFE_CALL(hipStreamDestroy(taa.stream));

  HIP_SAFE_CALL(hipEventDestroy(m_eventStart));
  HIP_SAFE_CALL(hipEventDestroy(m_eventStop));
#endif
  deviceState()->dcos.frames.free(vframe.frameID);
}

bool Frame::isValid() const
{
  return m_valid;
}

VisionarayGlobalState *Frame::deviceState() const
{
  return (VisionarayGlobalState *)helium::BaseObject::m_state;
}

void Frame::commitParameters()
{
  waitOnOutstandingWorkIfNeeded();

  m_renderer = getParamObject<Renderer>("renderer");
  m_camera = getParamObject<Camera>("camera");
  m_world = getParamObject<World>("world");

  m_frameData.size = getParam<uint2>("size", uint2(10));
  m_colorType = getParam<anari::DataType>("channel.color", ANARI_UNKNOWN);
  m_depthType = getParam<anari::DataType>("channel.depth", ANARI_UNKNOWN);
  m_normalType = getParam<anari::DataType>("channel.normal", ANARI_UNKNOWN);
  m_albedoType = getParam<anari::DataType>("channel.albedo", ANARI_UNKNOWN);
  m_primIdType =
      getParam<anari::DataType>("channel.primitiveId", ANARI_UNKNOWN);
  m_objIdType = getParam<anari::DataType>("channel.objectId", ANARI_UNKNOWN);
  m_instIdType = getParam<anari::DataType>("channel.instanceId", ANARI_UNKNOWN);
  m_callback = getParam<ANARIFrameCompletionCallback>(
      "frameCompletionCallback", nullptr);
  m_callbackUserPtr =
      getParam<void *>("frameCompletionCallbackUserData", nullptr);
}

void Frame::finalize()
{
  waitOnOutstandingWorkIfNeeded();

  if (!m_renderer) {
    reportMessage(ANARI_SEVERITY_WARNING,
        "missing required parameter 'renderer' on frame");
  }

  if (!m_camera) {
    reportMessage(
        ANARI_SEVERITY_WARNING, "missing required parameter 'camera' on frame");
  }

  if (!m_world) {
    reportMessage(
        ANARI_SEVERITY_WARNING, "missing required parameter 'world' on frame");
  }

  m_valid = m_renderer && m_renderer->isValid() && m_camera
      && m_camera->isValid() && m_world && m_world->isValid();

  vframe.size = m_frameData.size;
  vframe.invSize = 1.f / float2(vframe.size);
  vframe.colorType = m_colorType;
  vframe.depthType = m_depthType;
  vframe.normalType = m_normalType;
  vframe.albedoType = m_albedoType;
  vframe.primIdType = m_primIdType;
  vframe.objIdType = m_objIdType;
  vframe.instIdType = m_instIdType;

  const auto numPixels = vframe.size.x * vframe.size.y;

  if (m_renderer)
    vframe.stochasticRendering = m_renderer->stochasticRendering();

  m_pixelBuffer.resize(
      vframe.colorType == ANARI_FLOAT32_VEC4 ? numPixels * 4 : numPixels );

  m_depthBuffer.resize(vframe.depthType == ANARI_FLOAT32 ? numPixels : 0);
  m_accumBuffer.resize(numPixels, vec4{0.f});
  m_motionVecBuffer.resize(numPixels, vec4{0,0,0,1});
  m_frameChanged = true;

  m_normalBuffer.clear();
  m_albedoBuffer.clear();
  m_primIdBuffer.clear();
  m_objIdBuffer.clear();
  m_instIdBuffer.clear();

  if (vframe.normalType == ANARI_FLOAT32_VEC3)
    m_normalBuffer.resize(numPixels);
  if (vframe.albedoType == ANARI_FLOAT32_VEC3)
    m_albedoBuffer.resize(numPixels);
  if (vframe.primIdType == ANARI_UINT32)
    m_primIdBuffer.resize(numPixels);
  if (vframe.objIdType == ANARI_UINT32)
    m_objIdBuffer.resize(numPixels);
  if (vframe.instIdType == ANARI_UINT32)
    m_instIdBuffer.resize(numPixels);

  vframe.pixelBuffer = m_pixelBuffer.devicePtr();
  vframe.depthBuffer = m_depthBuffer.devicePtr();
  vframe.normalBuffer = m_normalBuffer.devicePtr();
  vframe.albedoBuffer = m_albedoBuffer.devicePtr();
  vframe.primIdBuffer = m_primIdBuffer.devicePtr();
  vframe.objIdBuffer = m_objIdBuffer.devicePtr();
  vframe.instIdBuffer = m_instIdBuffer.devicePtr();
  vframe.accumBuffer = m_accumBuffer.devicePtr();
  vframe.motionVecBuffer = m_motionVecBuffer.devicePtr();

  checkTAAReset();

  dispatch();
}

bool Frame::getProperty(
    const std::string_view &name, ANARIDataType type, void *ptr, uint64_t size, uint32_t flags)
{
  if (type == ANARI_FLOAT32 && name == "duration") {
    if (flags & ANARI_WAIT)
      wait();
#ifdef WITH_CUDA
    CUDA_SAFE_CALL(cudaEventElapsedTime(&m_duration, m_eventStart, m_eventStop));
    m_duration /= 1000.f;
#elif defined(WITH_HIP)
    HIP_SAFE_CALL(hipEventElapsedTime(&m_duration, m_eventStart, m_eventStop));
    m_duration /= 1000.f;
#endif
    helium::writeToVoidP(ptr, m_duration);
    return true;
  }
  else if (type == ANARI_INT32 && name == "numSamples") {
    if (flags & ANARI_WAIT)
      wait();
    if (m_renderer) {
      helium::writeToVoidP(
          ptr, m_renderer->visionarayRenderer().rendererState.accumID);
      return true;
    }
  }
  else if (type == ANARI_FLOAT32 && name == "refinementProgress") {
    if (!m_renderer)
      return false;
    if (flags & ANARI_WAIT)
      wait();
    const int sampleLimit = m_renderer->visionarayRenderer().sampleLimit();
    if (sampleLimit <= 0)
      return false;
    else {
      const float progress
          = float(m_renderer->visionarayRenderer().rendererState.accumID) / sampleLimit;
      helium::writeToVoidP(ptr, progress);
      return true;
    }
  }

  return 0;
}

void Frame::setupFilm()
{
  vframe.film = m_camera->film();
  vframe.halation = {};
  if (!vframe.film.curve)
    return;

  vframe.film.pixelSize /= vframe.size.y;
  if (vframe.film.frame < 0)
    vframe.film.frame = m_filmFrame++;

  // Needs the accumulated image
  if (vframe.film.halation > 0.f && vframe.film.baseThickness > 0.f
      && (vframe.taa.enabled || vframe.stochasticRendering)) {
    const int cellSize = std::max(1,
        int(roundf(.45f*vframe.film.baseThickness / vframe.film.pixelSize)));
    const int2 size((vframe.size.x + cellSize-1) / cellSize,
        (vframe.size.y + cellSize-1) / cellSize);
    m_exposureBuffer.resize(size.x * size_t(size.y));
    m_halationBuffer.resize(size.x * size_t(size.y));
    vframe.halation.in = m_exposureBuffer.devicePtr();
    vframe.halation.out = m_halationBuffer.devicePtr();
    vframe.halation.size = size;
    vframe.halation.cellSize = cellSize;
  }
}

void Frame::postPass(VisionarayRenderer &rend, const dco::Frame &f, int pass)
{
#ifdef WITH_OWL
  rend.taaPass(f, pass);
#else
  dco::Frame frame = f;
#ifdef WITH_CUDA
  cuda::for_each(taa.stream, 0, frame.size.x, 0, frame.size.y,
#elif defined(WITH_HIP)
  hip::for_each(taa.stream, 0, frame.size.x, 0, frame.size.y,
#else
  parallel::for_each(deviceState()->syncContext->threadPool,
      0, frame.size.x, 0, frame.size.y,
#endif
      [=] VSNRAY_GPU_FUNC (int x, int y) { frame.taaPass(x, y, pass); });
#endif
}

void Frame::renderFrame()
{
  auto *state = deviceState();
  wait();

#ifdef WITH_CUDA
  state->commitBuffer.flush();
  // synchronize copy stream for BVH h2d copies:
  CUDA_SAFE_CALL(cudaStreamSynchronize(state->syncContext->copyStream));
  CUDA_SAFE_CALL(cudaEventRecord(m_eventStart, state->syncContext->renderingStream));
#elif defined(WITH_HIP)
  state->commitBuffer.flush();
  // synchronize copy stream for BVH h2d copies:
  HIP_SAFE_CALL(hipStreamSynchronize(state->syncContext->copyStream));
  HIP_SAFE_CALL(hipEventRecord(m_eventStart, state->syncContext->renderingStream));
#else
  this->refInc(helium::RefType::INTERNAL);
  state->syncContext->taskQueue.enqueue([state]() { state->commitBuffer.flush(); });

  m_future = state->syncContext->taskQueue.enqueue([this, state]() {
    m_eventStart = std::chrono::steady_clock::now();
    state->syncContext->renderingSemaphore.frameStart();
#endif

    if (!isValid()) {
      reportMessage(
          ANARI_SEVERITY_ERROR, "skipping render of incomplete frame object");
      return;
    }

#if !defined(WITH_CUDA) && !defined(WITH_HIP)
    if (state->commitBuffer.lastObjectFinalization() <= m_frameLastRendered) {
      if (!m_renderer->stochasticRendering()) {
        state->syncContext->renderingSemaphore.frameEnd();
        return;
      }
    }

    m_frameLastRendered = helium::newTimeStamp();
#endif

    checkAccumulationReset();
    // TAA is a parameter on the renderer; we check it here to
    // avoid having to use commit observers on the renderer
    if (checkTAAReset())
      dispatch();

    auto worldLock = m_world->scopeLockObject();
    m_world->visionaraySceneUpdate();

    mapBuffersOnDevice();

    setupFilm();

    dco::Frame frame = this->vframe;
    const auto &size = frame.size;
    dco::Camera cam = m_camera->visionarayCamera();
    VisionarayRenderer &rend = m_renderer->visionarayRenderer();
    VisionarayScene &scene = m_world->visionarayScene();
    scene.copyToDevice();

    if (m_nextFrameReset) {
      rend.rendererState.accumID = 0;
      m_nextFrameReset = false;
    }

    const bool newSamples = rend.rendererState.accumID < rend.sampleLimit();

    if (newSamples) {
      if (cam.type == dco::Camera::Pinhole) {
        rend.rendererState.currMV = cam.asPinholeCam.get_view_matrix();
        rend.rendererState.currPR = cam.asPinholeCam.get_proj_matrix();
      } else if (cam.type == dco::Camera::Matrix) {
        rend.rendererState.currMV = cam.asMatrixCam.get_view_matrix();
        rend.rendererState.currPR = cam.asMatrixCam.get_proj_matrix();
      }

      int frameID = (int)vframe.frameCounter++; // modify the member here!
      auto worldID = scene.m_worldID;

      if (rend.type == VisionarayRenderer::Raycast
          && rend.rendererState.mergeLightBVHNodes && scene.hasLightBVH()) {
        const uint2 numTiles = dco::LightTile::count(size);
        m_lightTiles.resize(numTiles.x * size_t(numTiles.y));
        frame.lightTiles = m_lightTiles.data();
      }

      rend.renderFrame(frame, cam, size, state, worldID, frameID);

      rend.rendererState.prevMV = rend.rendererState.currMV;
      rend.rendererState.prevPR = rend.rendererState.currPR;

      rend.rendererState.accumID++;
    }

    auto halationPasses = [&]() {
      if (frame.halation.out) {
        postPass(rend, frame, dco::Frame::GatherExposurePass);
        postPass(rend, frame, dco::Frame::ReflectExposurePass);
      }
    };

    if (newSamples && m_renderer->visionarayRenderer().taa()) {
      // Update history texture
      taa.history.reset(taa.prevBuffer.devicePtr());

      frame.taa.accumID = rend.rendererState.accumID-1; // of this frame

      // The noise decreases while accumulating, so filter less; and fade out
      // completely, so the final image is purely accumulated
      const int fadeFrames = std::min(rend.sampleLimit(), 512) - 1;
      if (frame.taa.accumID > 0 && frame.taa.accumID >= fadeFrames)
        frame.taa.filterLevels = 0;
      frame.taa.filterSigma = .6f * (1.f - frame.taa.accumID/fmaxf(1.f, fadeFrames))
          / sqrtf(1.f + frame.taa.accumID*frame.taa.alpha);

      const int filterLevels = frame.taa.filterLevels;
      if (filterLevels > 0)
        taa.albedoHistory.reset(taa.prevResolvedAlbedoBuffer.devicePtr());
      frame.taa.history = taa.history;
      frame.taa.albedoHistory = taa.albedoHistory;

      if (taa.historyInvalid)
        frame.taa.alpha = 1.f;
      taa.historyInvalid = false;

      for (int pass=0; pass<=filterLevels; ++pass) {
        postPass(rend, frame, pass);
        if (pass == 0)
          halationPasses();
      }
#ifdef WITH_CUDA
      CUDA_SAFE_CALL(cudaStreamSynchronize(taa.stream));
#elif defined(WITH_HIP)
      HIP_SAFE_CALL(hipStreamSynchronize(taa.stream));
#endif

      // Copy buffers for next pass
#ifdef WITH_CUDA
      CUDA_SAFE_CALL(cudaMemcpyAsync(taa.prevBuffer.devicePtr(),
                                     taa.currBuffer.devicePtr(),
                                     sizeof(taa.currBuffer[0]) * taa.currBuffer.size(),
                                     cudaMemcpyDefault, state->syncContext->copyStream));
      CUDA_SAFE_CALL(cudaMemcpyAsync(taa.prevAlbedoBuffer.devicePtr(),
                                     taa.currAlbedoBuffer.devicePtr(),
                                     sizeof(taa.currAlbedoBuffer[0])
                                        * taa.currAlbedoBuffer.size(),
                                     cudaMemcpyDefault, state->syncContext->copyStream));
      if (filterLevels > 0) {
        CUDA_SAFE_CALL(cudaMemcpyAsync(taa.prevResolvedAlbedoBuffer.devicePtr(),
                                       taa.currResolvedAlbedoBuffer.devicePtr(),
                                       sizeof(taa.currResolvedAlbedoBuffer[0])
                                          * taa.currResolvedAlbedoBuffer.size(),
                                       cudaMemcpyDefault, state->syncContext->copyStream));
      }
      CUDA_SAFE_CALL(cudaStreamSynchronize(state->syncContext->copyStream));
#elif defined(WITH_HIP)
      HIP_SAFE_CALL(hipMemcpyAsync(taa.prevBuffer.devicePtr(),
                                   taa.currBuffer.devicePtr(),
                                   sizeof(taa.currBuffer[0]) * taa.currBuffer.size(),
                                   hipMemcpyDefault, state->syncContext->copyStream));
      HIP_SAFE_CALL(hipMemcpyAsync(taa.prevAlbedoBuffer.devicePtr(),
                                   taa.currAlbedoBuffer.devicePtr(),
                                   sizeof(taa.currAlbedoBuffer[0])
                                      * taa.currAlbedoBuffer.size(),
                                   hipMemcpyDefault, state->syncContext->copyStream));
      if (filterLevels > 0) {
        HIP_SAFE_CALL(hipMemcpyAsync(taa.prevResolvedAlbedoBuffer.devicePtr(),
                                     taa.currResolvedAlbedoBuffer.devicePtr(),
                                     sizeof(taa.currResolvedAlbedoBuffer[0])
                                        * taa.currResolvedAlbedoBuffer.size(),
                                     hipMemcpyDefault, state->syncContext->copyStream));
      }
      HIP_SAFE_CALL(hipStreamSynchronize(state->syncContext->copyStream));
#else
      memcpy(taa.prevBuffer.devicePtr(), taa.currBuffer.devicePtr(),
          sizeof(taa.currBuffer[0]) * taa.currBuffer.size());
      memcpy(taa.prevAlbedoBuffer.devicePtr(), taa.currAlbedoBuffer.devicePtr(),
          sizeof(taa.currAlbedoBuffer[0]) * taa.currAlbedoBuffer.size());
      if (filterLevels > 0) {
        memcpy(taa.prevResolvedAlbedoBuffer.devicePtr(),
            taa.currResolvedAlbedoBuffer.devicePtr(),
            sizeof(taa.currResolvedAlbedoBuffer[0])
                * taa.currResolvedAlbedoBuffer.size());
      }
#endif
    }

    if (frame.film.curve && (frame.taa.enabled || frame.stochasticRendering)
        && (!newSamples || frame.halation.out)) {
      // With TAA, there already is halation; and with its filter, the image is
      // developed, too
      if (newSamples && !frame.taa.enabled)
        halationPasses();
      if (!newSamples || !frame.taa.enabled || frame.taa.filterLevels == 0)
        postPass(rend, frame, dco::Frame::DevelopPass);
#ifdef WITH_CUDA
      CUDA_SAFE_CALL(cudaStreamSynchronize(taa.stream));
#elif defined(WITH_HIP)
      HIP_SAFE_CALL(hipStreamSynchronize(taa.stream));
#endif
    }

    if (m_callback)
      m_callback(m_callbackUserPtr, state->anariDevice, (ANARIFrame)this);

#ifdef WITH_CUDA
    CUDA_SAFE_CALL(cudaEventRecord(m_eventStop, state->syncContext->renderingStream));
#elif defined(WITH_HIP)
    HIP_SAFE_CALL(hipEventRecord(m_eventStop, state->syncContext->renderingStream));
#else
    state->syncContext->renderingSemaphore.frameEnd();
    m_eventStop = std::chrono::steady_clock::now();
    // CPU: calculate directly in async function
    m_duration = std::chrono::duration<float>(m_eventStop - m_eventStart).count();
  });
#endif
}

void *Frame::map(std::string_view channel,
    uint32_t *width,
    uint32_t *height,
    ANARIDataType *pixelType)
{
  wait();

  *width = vframe.size.x;
  *height = vframe.size.y;

  if (channel == "color" || channel == "channel.color") {
    *pixelType = vframe.colorType;
    return mapColorBuffer();
  } if (channel == "channel.colorCUDA" || channel == "channel.colorGPU") {
    *pixelType = vframe.colorType;
    return mapHostDeviceArray(m_pixelBuffer, true);
  } else if (channel == "depth" || channel == "channel.depth") {
    *pixelType = ANARI_FLOAT32;
    return mapDepthBuffer();
  } if (channel == "channel.depthCUDA" || channel == "channel.depthGPU") {
    *pixelType = vframe.colorType;
    return mapHostDeviceArray(m_depthBuffer, true);
  } else if (channel == "channel.normal" && !m_normalBuffer.empty()) {
    *pixelType = ANARI_FLOAT32_VEC3;
    return mapHostDeviceArray(m_normalBuffer);
  } else if (channel == "channel.albedo" && !m_albedoBuffer.empty()) {
    *pixelType = ANARI_FLOAT32_VEC3;
    return mapHostDeviceArray(m_albedoBuffer);
  } else if (channel == "channel.primitiveId" && !m_primIdBuffer.empty()) {
    *pixelType = ANARI_UINT32;
    return mapHostDeviceArray(m_primIdBuffer);
  } else if (channel == "channel.objectId" && !m_objIdBuffer.empty()) {
    *pixelType = ANARI_UINT32;
    return mapHostDeviceArray(m_objIdBuffer);
  } else if (channel == "channel.instanceId" && !m_instIdBuffer.empty()) {
    *pixelType = ANARI_UINT32;
    return mapHostDeviceArray(m_instIdBuffer);
  } else {
    *width = 0;
    *height = 0;
    *pixelType = ANARI_UNKNOWN;
    return nullptr;
  }
}

void Frame::unmap(std::string_view channel)
{
  // no-op
}

int Frame::frameReady(ANARIWaitMask m)
{
  if (m == ANARI_NO_WAIT)
    return ready();
  else {
    wait();
    return 1;
  }
}

void Frame::discard()
{
  // no-op
}

void *Frame::mapColorBuffer()
{
  return mapHostDeviceArray(m_pixelBuffer);
}

void *Frame::mapDepthBuffer()
{
  return mapHostDeviceArray(m_depthBuffer);
}

bool Frame::ready() const
{
#ifdef WITH_CUDA
  return cudaEventQuery(m_eventStop) == cudaSuccess;
#elif WITH_HIP
  return hipEventQuery(m_eventStop) == hipSuccess;
#else
  return helium::tasking::isReady(m_future);
#endif
}

void Frame::wait()
{
#ifdef WITH_CUDA
  CUDA_SAFE_CALL(cudaEventSynchronize(m_eventStop));
#elif defined(WITH_HIP)
  HIP_SAFE_CALL(hipEventSynchronize(m_eventStop));
#else
  if (m_future.valid()) {
    m_future.get();
    this->refDec(helium::RefType::INTERNAL);
  }
#endif
}

void Frame::waitOnOutstandingWorkIfNeeded()
{
#if !defined(WITH_CUDA) && !defined(WITH_HIP)
  auto *state = deviceState();
  if (!state->syncContext->taskQueue.onWorkerThread())
    wait();
#endif
}

void Frame::checkAccumulationReset()
{
  if (m_nextFrameReset)
    return;

  auto &state = *deviceState();
  if (m_lastCommitOccured < state.commitBuffer.lastObjectFinalization()) {
    m_lastCommitOccured = state.commitBuffer.lastObjectFinalization();
    m_nextFrameReset = true;
  }
  // if (m_lastUploadOccured < state.uploadBuffer.lastObjectFinalization()) {
  //   m_lastUploadOccured = state.uploadBuffer.lastObjectFinalization();
  //   m_nextFrameReset = true;
  // }
}

bool Frame::checkTAAReset()
{
  if (!isValid())
    return false;

  const auto numPixels = vframe.size.x * vframe.size.y;
  const float alpha = m_renderer->visionarayRenderer().rendererState.taaAlpha;

  // Five levels with a 5x5 kernel, like SVGF
  const int filterLevels
      = m_renderer->visionarayRenderer().rendererState.taaFilter ? 5 : 0;

  const bool taaEnabled = m_renderer->visionarayRenderer().taa();

  const bool taaJustEnabled
      = m_renderer->visionarayRenderer().taa() && !vframe.taa.enabled;

  const bool taaJustDisabled
      = !m_renderer->visionarayRenderer().taa() && vframe.taa.enabled;

  const bool sizeChanged = vframe.size.x != taa.size.x || vframe.size.y != taa.size.y;

  if (taaJustEnabled || taaEnabled && sizeChanged ||
      taaEnabled && alpha != vframe.taa.alpha ||
      taaEnabled && filterLevels != vframe.taa.filterLevels) {
    vframe.taa.enabled = true;
    vframe.taa.alpha = alpha;
    vframe.taa.filterLevels = filterLevels;
    taa.historyInvalid = true;

    if (sizeChanged) {
      taa.size = vframe.size;
      taa.currBuffer.resize(numPixels, vec4{0.f});
      taa.prevBuffer.resize(numPixels, vec4{0.f});
      taa.currAlbedoBuffer.resize(numPixels, vec3{0.f});
      taa.prevAlbedoBuffer.resize(numPixels, vec3{0.f});

      auto initHistory = [&](auto &history) {
        history = texture_ref<float4, 2>(vframe.size.x, vframe.size.y);
        history.set_filter_mode(CardinalSpline);
        //history.set_filter_mode(Nearest);
        //history.set_filter_mode(Linear);
        history.set_address_mode(Clamp);
        history.set_normalized_coords(true);
      };
      initHistory(taa.history);
      initHistory(taa.albedoHistory);

      vframe.taa.currBuffer = taa.currBuffer.devicePtr();
      vframe.taa.prevBuffer = taa.prevBuffer.devicePtr();
      vframe.taa.currAlbedoBuffer = taa.currAlbedoBuffer.devicePtr();
      vframe.taa.prevAlbedoBuffer = taa.prevAlbedoBuffer.devicePtr();
    }

    const size_t filterSize = filterLevels > 0 ? numPixels : 0;
    if (filterSize != taa.normalDepthBuffer.size()) {
      taa.currResolvedAlbedoBuffer.resize(filterSize, vec4{0.f});
      taa.prevResolvedAlbedoBuffer.resize(filterSize, vec4{0.f});
      taa.normalDepthBuffer.resize(filterSize, vec4{0.f});
      taa.filterBuffer0.resize(filterSize, vec4{0.f});
      taa.filterBuffer1.resize(filterSize, vec4{0.f});

      vframe.taa.currResolvedAlbedoBuffer = taa.currResolvedAlbedoBuffer.devicePtr();
      vframe.taa.prevResolvedAlbedoBuffer = taa.prevResolvedAlbedoBuffer.devicePtr();
      vframe.taa.normalDepthBuffer = taa.normalDepthBuffer.devicePtr();
      vframe.taa.filterBuffers[0] = taa.filterBuffer0.devicePtr();
      vframe.taa.filterBuffers[1] = taa.filterBuffer1.devicePtr();
    }
    return true;
  } else if (taaJustDisabled) {
    vframe.taa.enabled = false;
    return  true;
  } else {
    return false;
  }
}

void Frame::mapBuffersOnDevice()
{
  vframe.pixelBuffer  = (uint32_t *)m_pixelBuffer.mapDevice();
  vframe.depthBuffer  = (float *)m_depthBuffer.mapDevice();
  vframe.normalBuffer = (float3 *)m_normalBuffer.mapDevice();
  vframe.albedoBuffer = (float3 *)m_albedoBuffer.mapDevice();
  vframe.primIdBuffer = (uint32_t *)m_primIdBuffer.mapDevice();
  vframe.objIdBuffer  = (uint32_t *)m_objIdBuffer.mapDevice();
  vframe.instIdBuffer = (uint32_t *)m_instIdBuffer.mapDevice();
}

void Frame::dispatch()
{
  deviceState()->dcos.frames.update(vframe.frameID, vframe);

  // Upload/set accessible pointers
  deviceState()->onDevice.frames = deviceState()->dcos.frames.devicePtr();
}

} // namespace visionaray

VISIONARAY_ANARI_TYPEFOR_DEFINITION(visionaray::Frame *);
