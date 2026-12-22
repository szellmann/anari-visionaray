// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// helium
#include "helium/BaseGlobalDeviceState.h"
// ours
#include "DeviceObjectRegistry.h"
#include "SyncContext.h"

namespace visionaray {

struct VisionarayGlobalState : public helium::BaseGlobalDeviceState
{
  SyncContext::SP syncContext;

  struct ObjectUpdates
  {
    helium::TimeStamp lastBLSReconstructSceneRequest{0};
    helium::TimeStamp lastBLSCommitSceneRequest{0};
    helium::TimeStamp lastTLSReconstructSceneRequest{0};
    helium::TimeStamp lastLightCommit{0};
  } objectUpdates;

  DeviceCopyableObjects dcos;
  DeviceObjectRegistry onDevice;

#if defined(WITH_CUDA)
  cudaDeviceProp deviceProps;
#elif defined(WITH_HIP)
  hipDeviceProp_t deviceProps;
#endif

  anari::Device anariDevice{nullptr}; // public handle of _this_ helide instance

  // Helper methods //

  VisionarayGlobalState(ANARIDevice d);
  ~VisionarayGlobalState();
};

// Helper functions/macros ////////////////////////////////////////////////////

inline VisionarayGlobalState *asVisionarayState(helium::BaseGlobalDeviceState *s)
{
  return (VisionarayGlobalState *)s;
}

#define VISIONARAY_ANARI_TYPEFOR_SPECIALIZATION(type, anari_type)              \
  namespace anari {                                                            \
  ANARI_TYPEFOR_SPECIALIZATION(type, anari_type);                              \
  }

#define VISIONARAY_ANARI_TYPEFOR_DEFINITION(type)                              \
  namespace anari {                                                            \
  ANARI_TYPEFOR_DEFINITION(type);                                              \
  }

} // visionaray
