// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// ours
#include "camera/Camera.h"
#include "renderer/Renderer.h"
#include "scene/World.h"
#include "DeviceArray.h"
// helium
#include "helium/BaseFrame.h"
// std
#include <chrono>
#include <future>
#include <vector>

namespace visionaray {

struct Frame : public helium::BaseFrame
{
  Frame(VisionarayGlobalState *s);
  ~Frame();

  bool isValid() const override;

  VisionarayGlobalState *deviceState() const;

  bool getProperty(const std::string_view &name,
      ANARIDataType type,
      void *ptr,
      uint64_t size,
      uint32_t flags) override;

  void commitParameters() override;
  void finalize() override;

  void renderFrame() override;

  void *map(std::string_view channel,
      uint32_t *width,
      uint32_t *height,
      ANARIDataType *pixelType) override;
  void unmap(std::string_view channel) override;
  int frameReady(ANARIWaitMask m) override;
  void discard() override;

  void *mapColorBuffer();
  void *mapDepthBuffer();

  bool ready() const;
  void wait();

  // Not private because of the device lambda
  void postPass(VisionarayRenderer &rend, const dco::Frame &frame, int pass);

 private:
  void waitOnOutstandingWorkIfNeeded();
  void checkAccumulationReset();
  bool checkTAAReset();
  void mapBuffersOnDevice();
  void setupFilm();

  void dispatch();

  //// Data ////

  int m_filmFrame{0}; // for the grain

  bool m_valid{false};

  struct FrameData
  {
    int frameID{0};
    uint2 size;
    float2 invSize;
  } m_frameData;

  anari::DataType m_colorType{ANARI_UNKNOWN};
  anari::DataType m_depthType{ANARI_UNKNOWN};
  anari::DataType m_normalType{ANARI_UNKNOWN};
  anari::DataType m_albedoType{ANARI_UNKNOWN};
  anari::DataType m_primIdType{ANARI_UNKNOWN};
  anari::DataType m_objIdType{ANARI_UNKNOWN};
  anari::DataType m_instIdType{ANARI_UNKNOWN};

  dco::Frame vframe;

  HostDeviceArray<uint32_t> m_pixelBuffer{deviceState()};
  HostDeviceArray<float> m_depthBuffer{deviceState()};
  HostDeviceArray<float3> m_normalBuffer{deviceState()};
  HostDeviceArray<float3> m_albedoBuffer{deviceState()};
  HostDeviceArray<float4> m_motionVecBuffer{deviceState()};
  HostDeviceArray<uint32_t> m_primIdBuffer{deviceState()};
  HostDeviceArray<uint32_t> m_objIdBuffer{deviceState()};
  HostDeviceArray<uint32_t> m_instIdBuffer{deviceState()};
  HostDeviceArray<float4> m_accumBuffer{deviceState()};
  HostDeviceArray<float3> m_exposureBuffer{deviceState()};
  HostDeviceArray<float3> m_halationBuffer{deviceState()};
  DeviceArray<dco::LightTile> m_lightTiles;

  struct {
    bool enabled{false};
    HostDeviceArray<float4> currBuffer;
    HostDeviceArray<float4> prevBuffer;
    HostDeviceArray<float3> currAlbedoBuffer;
    HostDeviceArray<float3> prevAlbedoBuffer;
    HostDeviceArray<float4> currResolvedAlbedoBuffer;
    HostDeviceArray<float4> prevResolvedAlbedoBuffer;
    HostDeviceArray<float4> normalDepthBuffer;
    HostDeviceArray<float4> filterBuffer0;
    HostDeviceArray<float4> filterBuffer1;
    texture_ref<float4, 2> history; // no copies, view the prev buffers
    texture_ref<float4, 2> albedoHistory;
#ifdef WITH_CUDA
    cudaStream_t stream;
#elif defined(WITH_HIP)
    hipStream_t stream;
#endif
    uint2 size{0,0};
    bool historyInvalid{true};
  } taa;

  helium::IntrusivePtr<Renderer> m_renderer;
  helium::IntrusivePtr<Camera> m_camera;
  helium::IntrusivePtr<World> m_world;

  float m_duration{0.f};

  bool m_frameChanged{false};
  bool m_nextFrameReset{false};
  helium::TimeStamp m_cameraLastChanged{0};
  helium::TimeStamp m_rendererLastChanged{0};
  helium::TimeStamp m_worldLastChanged{0};
  helium::TimeStamp m_lastCommitOccured{0};
  helium::TimeStamp m_frameLastRendered{0};

#ifdef WITH_CUDA
  cudaEvent_t m_eventStart;
  cudaEvent_t m_eventStop;
#elif defined(WITH_HIP)
  hipEvent_t m_eventStart;
  hipEvent_t m_eventStop;
#else
  mutable std::future<void> m_future;
  std::packaged_task<void()> m_task;
  typedef std::chrono::time_point<std::chrono::steady_clock> Event_t;
  Event_t m_eventStart;
  Event_t m_eventStop;
#endif

  anari::FrameCompletionCallback m_callback{nullptr};
  const void *m_callbackUserPtr{nullptr};
};

} // namespace visionaray

VISIONARAY_ANARI_TYPEFOR_SPECIALIZATION(visionaray::Frame *, ANARI_FRAME);
