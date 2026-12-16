// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#include "Pathtrace_impl.h"
#include "Pathtrace_kernel.h"
#include "for_each.h"

namespace visionaray {

void VisionarayRendererPathtrace::renderFrame(DevicePointer<DeviceObjectRegistry> onDevicePtr,
                                              DevicePointer<RendererState> rendererStatePtr,
                                              DevicePointer<dco::Frame> framePtr,
                                              DevicePointer<dco::Camera> camPtr,
                                              uint2 size,
                                              SyncContext::SP syncContext,
                                              unsigned worldID, int frameID)
{
#ifdef WITH_CUDA
  cuda::for_each(syncContext->renderingStream, 0, size.x, 0, size.y,
#elif defined(WITH_HIP)
  hip::for_each(syncContext->renderingStream, 0, size.x, 0, size.y,
#else
  parallel::for_each(syncContext->threadPool, 0, size.x, 0, size.y,
#endif
      [=] VSNRAY_GPU_FUNC (int x, int y) {
        renderPixelPathtrace(x, y, size, worldID, frameID,
                             *onDevicePtr, *rendererStatePtr, *framePtr, *camPtr);
      });
}

} // namespace visionaray
