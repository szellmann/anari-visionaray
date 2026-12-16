// Copyright 2023-2026 Stefan Zellmann
// SPDX-License-Identifier: Apache-2.0

#pragma once

// std
#include <algorithm>
#include <cstring>
#include <mutex>
#include <vector>
// ours
#include "DeviceCopyableObjects.h"
#include "SyncContext.h"

#ifdef WITH_OWL
// owl
#include "owl_backend/OwlContext.h"
#endif

#ifdef WITH_CUDA
// cuda
#include <cuda_runtime.h>
// visionaray
#include "visionaray/cuda/safe_call.h"
#elif defined(WITH_HIP)
// cuda
#include <hip/hip_runtime.h>
// visionaray
#include "visionaray/hip/safe_call.h"
#endif

namespace visionaray {

#ifdef WITH_OWL

// ==================================================================
// dynamic array for device data in OWL buffers
//
// Uses host pinned buffers, like the CUDA and HIP arrays use pinned
// host memory: OWL guarantees that their pointer is the same on all
// devices and accessible on the host, so data is copied with memcpy.
// Resizing
// allocates a new buffer and copies, as owlBufferResize() does not
// keep the contents. Buffers are freed with owlBufferRelease()
// (OWL objects are reference-counted).
// ==================================================================

template <typename T>
struct DeviceArray
{
 public:
  typedef T value_type;

  DeviceArray() = default;

  ~DeviceArray()
  {
    release();
  }

  DeviceArray(size_t n)
  {
    alloc(n);
  }

  DeviceArray(const DeviceArray &rhs)
  {
    alloc(rhs.len);
    copyFrom(rhs.devicePtr, rhs.len);
  }

  DeviceArray(DeviceArray &&rhs)
    : buffer(rhs.buffer), devicePtr(rhs.devicePtr), len(rhs.len)
  {
    rhs.buffer = nullptr;
    rhs.devicePtr = nullptr;
    rhs.len = 0;
  }

  DeviceArray &operator=(const DeviceArray &rhs)
  {
    if (&rhs != this) {
      release();
      alloc(rhs.len);
      copyFrom(rhs.devicePtr, rhs.len);
    }
    return *this;
  }

  DeviceArray &operator=(DeviceArray &&rhs)
  {
    if (&rhs != this) {
      release();
      buffer = rhs.buffer;
      devicePtr = rhs.devicePtr;
      len = rhs.len;
      rhs.buffer = nullptr;
      rhs.devicePtr = nullptr;
      rhs.len = 0;
    }
    return *this;
  }

  T *data()
  { return devicePtr; }

  const T *data() const
  { return devicePtr; }

  size_t size() const
  { return len; }

  bool empty() const
  { return len==0; }

  // the underlying buffer, e.g., to bind it to OWL variables
  // (nullptr if the array is empty)
  OWLBuffer owlBuffer() const
  { return buffer; }

  void resize(size_t n)
  {
    if (n == len)
      return;

    DeviceArray temp(n);
    temp.copyFrom(devicePtr, std::min(n, len));
    *this = std::move(temp);
  }

 private:
  OWLBuffer buffer{nullptr};
  T *devicePtr{nullptr};
  size_t len{0};

  void alloc(size_t n)
  {
    if (n == 0)
      return;

    buffer = owlHostPinnedBufferCreate(owlDeviceContext(), OWL_BYTE, n*sizeof(T));
    devicePtr = (T *)owlBufferGetPointer(buffer, 0);
    len = n;
  }

  void release()
  {
    if (buffer)
      owlBufferRelease(buffer);
    buffer = nullptr;
    devicePtr = nullptr;
    len = 0;
  }

  void copyFrom(const T *src, size_t n)
  {
    if (n > 0)
      std::memcpy((void *)devicePtr, (const void *)src, n*sizeof(T));
  }
};

#elif defined(WITH_CUDA)

// ==================================================================
// dynamic array for cuda device data
// ==================================================================

template <typename T>
struct DeviceArray
{
 public:
  typedef T value_type;

  DeviceArray() = default;

  ~DeviceArray()
  {
    CUDA_SAFE_CALL(cudaFreeHost(devicePtr));
    devicePtr = nullptr;
    len = 0;
  }

  DeviceArray(size_t n)
  {
    CUDA_SAFE_CALL(cudaHostAlloc(&devicePtr, n*sizeof(T), cudaHostAllocDefault));
    len = n;
  }

  DeviceArray(const DeviceArray &rhs)
  {
    if (&rhs != this) {
      CUDA_SAFE_CALL(cudaHostAlloc(&devicePtr, rhs.len*sizeof(T), cudaHostAllocDefault));
      CUDA_SAFE_CALL(cudaMemcpy(devicePtr, rhs.devicePtr, len*sizeof(T),
                                cudaMemcpyDeviceToDevice));
      CUDA_SAFE_CALL(cudaDeviceSynchronize());
      len = rhs.len;
    }
  }

  DeviceArray(DeviceArray &&rhs)
  {
    if (&rhs != this) {
      CUDA_SAFE_CALL(cudaHostAlloc(&devicePtr, rhs.len*sizeof(T), cudaHostAllocDefault));
      CUDA_SAFE_CALL(cudaMemcpy(devicePtr, rhs.devicePtr, len*sizeof(T),
                                cudaMemcpyDeviceToDevice));
      CUDA_SAFE_CALL(cudaDeviceSynchronize());
      CUDA_SAFE_CALL(cudaFreeHost(rhs.devicePtr));
      len = rhs.len;
      rhs.devicePtr = nullptr;
      rhs.len = 0;
    }
  }

  DeviceArray &operator=(const DeviceArray &rhs)
  {
    if (&rhs != this) {
      CUDA_SAFE_CALL(cudaHostAlloc(&devicePtr, rhs.len*sizeof(T), cudaHostAllocDefault));
      CUDA_SAFE_CALL(cudaMemcpy(devicePtr, rhs.devicePtr, len*sizeof(T),
                                cudaMemcpyDeviceToDevice));
      CUDA_SAFE_CALL(cudaDeviceSynchronize());
      len = rhs.len;
    }
    return *this;
  }

  DeviceArray &operator=(DeviceArray &&rhs)
  {
    if (&rhs != this) {
      CUDA_SAFE_CALL(cudaHostAlloc(&devicePtr, rhs.len*sizeof(T), cudaHostAllocDefault));
      CUDA_SAFE_CALL(cudaMemcpy(devicePtr, rhs.devicePtr, len*sizeof(T),
                                cudaMemcpyDeviceToDevice));
      CUDA_SAFE_CALL(cudaDeviceSynchronize());
      CUDA_SAFE_CALL(cudaFreeHost(rhs.devicePtr));
      rhs.devicePtr = nullptr;
      rhs.len = 0;
    }
    return *this;
  }

  T *data()
  { return devicePtr; }

  const T *data() const
  { return devicePtr; }

  size_t size() const
  { return len; }

  bool empty() const
  { return len==0; }

  void resize(size_t n)
  {
    if (n == len)
      return;

    T *temp{nullptr};
    if (devicePtr && len > 0) {
      CUDA_SAFE_CALL(cudaHostAlloc(&temp, len*sizeof(T), cudaHostAllocDefault));
      CUDA_SAFE_CALL(cudaMemcpy(temp, devicePtr, len*sizeof(T),
                                cudaMemcpyDeviceToDevice));
      CUDA_SAFE_CALL(cudaDeviceSynchronize());
      CUDA_SAFE_CALL(cudaFreeHost(devicePtr));
    }

    devicePtr = nullptr;

    if (n > 0) {
      CUDA_SAFE_CALL(cudaHostAlloc(&devicePtr, n*sizeof(T), cudaHostAllocDefault));

      if (temp) {
        CUDA_SAFE_CALL(cudaMemcpy(devicePtr, temp, std::min(n, len)*sizeof(T),
                                  cudaMemcpyDeviceToDevice));
        CUDA_SAFE_CALL(cudaDeviceSynchronize());
        CUDA_SAFE_CALL(cudaFreeHost(temp));
      }
    }

    len = n;
  }

 private:
  T *devicePtr{nullptr};
  size_t len{0};
};

#elif defined(WITH_HIP)

// ==================================================================
// dynamic array for hip device data
// ==================================================================

template <typename T>
struct DeviceArray
{
 public:
  typedef T value_type;

  DeviceArray() = default;

  ~DeviceArray()
  {
    HIP_SAFE_CALL(hipHostFree(devicePtr));
    devicePtr = nullptr;
    len = 0;
  }

  DeviceArray(size_t n)
  {
    HIP_SAFE_CALL(hipHostMalloc(&devicePtr, n*sizeof(T), hipHostMallocDefault));
    len = n;
  }

  DeviceArray(const DeviceArray &rhs)
  {
    if (&rhs != this) {
      HIP_SAFE_CALL(hipHostMalloc(&devicePtr, rhs.len*sizeof(T), hipHostMallocDefault));
      HIP_SAFE_CALL(hipMemcpy(devicePtr, rhs.devicePtr, len*sizeof(T),
                              hipMemcpyDeviceToDevice));
      HIP_SAFE_CALL(hipDeviceSynchronize());
      len = rhs.len;
    }
  }

  DeviceArray(DeviceArray &&rhs)
  {
    if (&rhs != this) {
      HIP_SAFE_CALL(hipHostMalloc(&devicePtr, rhs.len*sizeof(T), hipHostMallocDefault));
      HIP_SAFE_CALL(hipMemcpy(devicePtr, rhs.devicePtr, len*sizeof(T),
                              hipMemcpyDeviceToDevice));
      HIP_SAFE_CALL(hipDeviceSynchronize());
      HIP_SAFE_CALL(hipHostFree(rhs.devicePtr));
      len = rhs.len;
      rhs.devicePtr = nullptr;
      rhs.len = 0;
    }
  }

  DeviceArray &operator=(const DeviceArray &rhs)
  {
    if (&rhs != this) {
      HIP_SAFE_CALL(hipHostMalloc(&devicePtr, rhs.len*sizeof(T), hipHostMallocDefault));
      HIP_SAFE_CALL(hipMemcpy(devicePtr, rhs.devicePtr, len*sizeof(T),
                              hipMemcpyDeviceToDevice));
      HIP_SAFE_CALL(hipDeviceSynchronize());
      len = rhs.len;
    }
    return *this;
  }

  DeviceArray &operator=(DeviceArray &&rhs)
  {
    if (&rhs != this) {
      HIP_SAFE_CALL(hipHostMalloc(&devicePtr, rhs.len*sizeof(T), hipHostMallocDefault));
      HIP_SAFE_CALL(hipMemcpy(devicePtr, rhs.devicePtr, len*sizeof(T),
                              hipMemcpyDeviceToDevice));
      HIP_SAFE_CALL(hipDeviceSynchronize());
      HIP_SAFE_CALL(hipHostFree(rhs.devicePtr));
      rhs.devicePtr = nullptr;
      rhs.len = 0;
    }
    return *this;
  }

  T *data()
  { return devicePtr; }

  const T *data() const
  { return devicePtr; }

  size_t size() const
  { return len; }

  bool empty() const
  { return len==0; }

  void resize(size_t n)
  {
    if (n == len)
      return;

    T *temp{nullptr};
    if (devicePtr && len > 0) {
      HIP_SAFE_CALL(hipHostMalloc(&temp, len*sizeof(T), hipHostMallocDefault));
      HIP_SAFE_CALL(hipMemcpy(temp, devicePtr, len*sizeof(T),
                              hipMemcpyDeviceToDevice));
      HIP_SAFE_CALL(hipDeviceSynchronize());
      HIP_SAFE_CALL(hipHostFree(devicePtr));
    }

    devicePtr = nullptr;

    if (n > 0) {
      HIP_SAFE_CALL(hipHostMalloc(&devicePtr, n*sizeof(T), hipHostMallocDefault));

      if (temp) {
        HIP_SAFE_CALL(hipMemcpy(devicePtr, temp, std::min(n, len)*sizeof(T),
                                hipMemcpyDeviceToDevice));
        HIP_SAFE_CALL(hipDeviceSynchronize());
        HIP_SAFE_CALL(hipHostFree(temp));
      }
    }

    len = n;
  }

 private:
  T *devicePtr{nullptr};
  size_t len{0};
};

#else

// ==================================================================
// dynamic array for device data, emulated on the host
// ==================================================================

template <typename T>
struct DeviceArray
{
 public:
  typedef T value_type;

  DeviceArray() = default;

  ~DeviceArray()
  {
    std::free(devicePtr);
    devicePtr = nullptr;
    len = 0;
  }

  DeviceArray(size_t n)
  {
    devicePtr = (T *)std::malloc(n*sizeof(T));
    len = n;
  }

  DeviceArray(const DeviceArray &rhs)
  {
    if (&rhs != this) {
      devicePtr = (T *)std::malloc(rhs.len*sizeof(T));
      std::memcpy(devicePtr, rhs.devicePtr, len*sizeof(T));
      len = rhs.len;
    }
  }

  DeviceArray(DeviceArray &&rhs)
  {
    if (&rhs != this) {
      devicePtr = (T *)std::malloc(rhs.len*sizeof(T));
      std::memcpy(devicePtr, rhs.devicePtr, len*sizeof(T));
      std::free(rhs.devicePtr);
      len = rhs.len;
      rhs.devicePtr = nullptr;
      rhs.len = 0;
    }
  }

  DeviceArray &operator=(const DeviceArray &rhs)
  {
    if (&rhs != this) {
      devicePtr = (T *)std::malloc(rhs.len*sizeof(T));
      std::memcpy(devicePtr, rhs.devicePtr, len*sizeof(T));
      len = rhs.len;
    }
    return *this;
  }

  DeviceArray &operator=(DeviceArray &&rhs)
  {
    if (&rhs != this) {
      devicePtr = (T *)std::malloc(rhs.len*sizeof(T));
      std::memcpy(devicePtr, rhs.devicePtr, len*sizeof(T));
      std::free(rhs.devicePtr);
      rhs.devicePtr = nullptr;
      rhs.len = 0;
    }
    return *this;
  }

  T *data()
  { return devicePtr; }

  const T *data() const
  { return devicePtr; }

  size_t size() const
  { return len; }

  bool empty() const
  { return len==0; }

  void resize(size_t n)
  {
    if (n == len)
      return;

    T *temp{nullptr};
    if (devicePtr && len > 0) {
      temp = (T *)std::malloc(len*sizeof(T));
      std::memcpy(temp, devicePtr, len*sizeof(T));
      std::free(devicePtr);
    }

    devicePtr = nullptr;

    if (n > 0) {
      devicePtr = (T *)std::malloc(n*sizeof(T));

      if (temp) {
        std::memcpy(devicePtr, temp, std::min(n, len)*sizeof(T));
        std::free(temp);
      }
    }

    len = n;
  }

 private:
  T *devicePtr{nullptr};
  size_t len{0};
};

#endif

// ==================================================================
// for use with device lambdas, to avoid per-thread copy of
// larger objects (cuda/hip versions, plus host emulation).
// NOTE: Host->device copies are shallow!
// ==================================================================

template <typename T>
struct DevicePointer
{
  VSNRAY_CPU_FUNC explicit DevicePointer(const T *input)
  {
#ifdef WITH_CUDA
    CUDA_SAFE_CALL(cudaMalloc(&pointer, sizeof(T)));
    CUDA_SAFE_CALL(cudaMemcpy(pointer, input, sizeof(T), cudaMemcpyHostToDevice));
#elif defined(WITH_HIP)
    HIP_SAFE_CALL(hipMalloc(&pointer, sizeof(T)));
    HIP_SAFE_CALL(hipMemcpy(pointer, input, sizeof(T), hipMemcpyHostToDevice));
#else
    pointer = (T *)std::malloc(sizeof(T));
    std::memcpy(pointer, input, sizeof(T));
#endif
    refCount = (size_t*)std::malloc(sizeof(size_t));
    *refCount = 1ull;
  }

  VSNRAY_FUNC ~DevicePointer()
  {
    if (isOnDevice())
      return;

    if (--(*refCount) == 0) {
#ifdef WITH_CUDA
      CUDA_SAFE_CALL(cudaFree(pointer));
#elif defined(WITH_HIP)
      HIP_SAFE_CALL(hipFree(pointer));
#else
      std::free(pointer);
#endif
    }
  }

  VSNRAY_FUNC DevicePointer(DevicePointer &rhs)
    : pointer(rhs.pointer), refCount(rhs.refCount)
  {
    if (isOnDevice())
      return;

    (*rhs.refCount)++;
  }

  VSNRAY_FUNC DevicePointer &operator=(DevicePointer &rhs)
  {
    if (&rhs != this) {
      pointer = rhs.pointer;
      refCount = rhs.refCount;
      if (!isOnDevice())
        (*refCount)++;
    }
    return *this;
  }

  DevicePointer(DevicePointer &&) = delete;
  DevicePointer &operator=(DevicePointer &&) = delete;

#if defined(WITH_CUDA) || defined(WITH_HIP)
  __device__
  __forceinline__ const T &operator*() const
  { return *pointer; }

  __device__
  __forceinline__ T &operator*()
  { return *pointer; }

  __device__
  __forceinline__ const T *operator->() const
  { return pointer; }

  __device__
  __forceinline__ T *operator->()
  { return pointer; }
#else
  const T &operator*() const
  { return *pointer; }

  T &operator*()
  { return *pointer; }

  const T *operator->() const
  { return pointer; }

  T *operator->()
  { return pointer; }
#endif

 private:
  T *pointer{nullptr};
  size_t *refCount{nullptr};

  constexpr bool isOnDevice() const {
#ifdef __CUDA_ARCH__
    return true;
#elif defined(__HIP_DEVICE_COMPILE__)
    return true;
#else
    return false;
#endif
  }
};

// ==================================================================
// host/device array
// ==================================================================

template <typename T>
struct HostDeviceArray : public std::vector<T>
{
 public:
  // TODO: assert trivially copyable
  typedef T value_type;
  typedef std::vector<T> Base;

  HostDeviceArray() = default;
  ~HostDeviceArray() = default;

  void *mapDevice()
  {
    deviceMapped = true;
    return devicePtr();
  }

  void unmapDevice()
  {
    updateOnHost();
    deviceMapped = false;
  }

  void set(size_t index, const T &value, T init = T{})
  {
    size_t prevSize = Base::size();

    if (index >= Base::size())
      resize(index+1);

    std::unique_lock<std::mutex> l(mtx);
    for (size_t i=prevSize; i<Base::size()-1; ++i) {
      Base::operator[](i) = init;
    }

    Base::operator[](index) = value;
    updated = true;
  }

  void resize(size_t n)
  {
    std::unique_lock<std::mutex> l(mtx);
    Base::resize(n);
    updated = true;
  }

  void push_back(const T &value)
  {
    std::unique_lock<std::mutex> l(mtx);
    Base::push_back(value);
    updated = true;
  }

  void push_back(T &&value)
  {
    std::unique_lock<std::mutex> l(mtx);
    Base::push_back(value);
    updated = true;
  }

  void resize(size_t n, const T &value)
  {
    std::unique_lock<std::mutex> l(mtx);
    Base::resize(n, value);
    updated = true;
  }

  void reset(const void *data)
  {
    std::unique_lock<std::mutex> l(mtx);
    memcpy(Base::data(), data, Base::size() * sizeof(T));
    updated = true;
  }

  T &operator[](size_t i)
  {
    std::unique_lock<std::mutex> l(mtx);
    updated = true;
    return Base::operator[](i);
  }

  const T *hostPtr() const
  {
    return Base::data();
  }

  T *devicePtr()
  {
    updateOnDevice();
    return deviceData.data();
  }

 protected:
  DeviceArray<T> deviceData;
  bool updated = true;
  bool deviceMapped = false;

 private:
  void updateOnDevice()
  {
    if (!updated)
      return;

    std::unique_lock<std::mutex> l(mtx);
    deviceData.resize(Base::size());

    if (deviceData.empty())
      return;

#ifdef WITH_OWL
    memcpy(deviceData.data(), Base::data(), Base::size() * sizeof(T));
#elif defined(WITH_CUDA)
    CUDA_SAFE_CALL(cudaMemcpy(deviceData.data(),
                              Base::data(),
                              Base::size() * sizeof(T),
                              cudaMemcpyHostToDevice));
#elif defined(WITH_HIP)
    HIP_SAFE_CALL(hipMemcpy(deviceData.data(),
                            Base::data(),
                            Base::size() * sizeof(T),
                            hipMemcpyHostToDevice));
#else
    memcpy(deviceData.data(), Base::data(), Base::size() * sizeof(T));
#endif
    updated = false;
  }

  void updateOnHost()
  {
    std::unique_lock<std::mutex> l(mtx);
    Base::resize(deviceData.size());
#ifdef WITH_OWL
    if (!deviceData.empty())
      memcpy(Base::data(), deviceData.data(), Base::size() * sizeof(T));
#elif defined(WITH_CUDA)
    CUDA_SAFE_CALL(cudaMemcpy(Base::data(),
                              deviceData.data(),
                              Base::size() * sizeof(T),
                              cudaMemcpyDeviceToHost));
#elif defined(WITH_HIP)
    HIP_SAFE_CALL(hipMemcpy(Base::data(),
                            deviceData.data(),
                            Base::size() * sizeof(T),
                            hipMemcpyDeviceToHost));
#else
    memcpy(Base::data(), deviceData.data(), Base::size() * sizeof(T));
#endif
    updated = false; // !
  }

  std::mutex mtx;
};

// ==================================================================
// host/device array storing device object handles
// ==================================================================

typedef HostDeviceArray<DeviceObjectHandle> DeviceHandleArray;

// ==================================================================
// Array type capable of managing device-copyable objects via handles
// TODO: can this use HostDeviceArray internally?!
// ==================================================================

template <typename T>
struct DeviceObjectArray : private std::vector<T>
{
 public:
  typedef typename std::vector<T>::value_type value_type;
  typedef std::vector<T> Base;

  DeviceObjectArray(SyncContext::SP syncContext) : syncContext(syncContext)
  {}

  ~DeviceObjectArray() = default;

  DeviceObjectHandle alloc(const T &obj)
  {
    std::unique_lock<std::mutex> l(mtx);
    if (freeHandles.empty()) {
      Base::push_back(obj);
      updated = true;
      return (DeviceObjectHandle)(Base::size()-1);
    } else {
      DeviceObjectHandle handle = freeHandles.back();
      freeHandles.pop_back();
      Base::operator[](handle) = obj;
      updated = true;
      return handle;
    }
  }

  void free(DeviceObjectHandle handle)
  {
    std::unique_lock<std::mutex> l(mtx);
    freeHandles.push_back(handle);
    updated = true;
  }

  void update(DeviceObjectHandle handle, const T &obj)
  {
    std::unique_lock<std::mutex> l(mtx);
    Base::data()[handle] = obj;
    updated = true;
  }

  size_t size() const
  {
    return Base::size();
  }

  bool empty() const
  {
    return Base::empty();
  }

  void clear()
  {
    std::unique_lock<std::mutex> l(mtx);
    Base::clear();
    freeHandles.clear();
    updated = true;
  }

  const T &operator[](size_t index) const
  {
    return Base::operator[](index);
  }

  const T *hostPtr() const
  {
    return Base::data();
  }

  T *devicePtr()
  {
    if (updated) {
      std::unique_lock<std::mutex> l(mtx);
      deviceData.resize(Base::size());
#ifdef WITH_OWL
      if (!deviceData.empty())
        memcpy(deviceData.data(), Base::data(), Base::size() * sizeof(T));
#elif defined(WITH_CUDA)
      CUDA_SAFE_CALL(cudaMemcpyAsync(deviceData.data(),
                                     Base::data(),
                                     Base::size() * sizeof(T),
                                     cudaMemcpyHostToDevice,
                                     syncContext->copyStream));
#elif defined(WITH_HIP)
      HIP_SAFE_CALL(hipMemcpyAsync(deviceData.data(),
                                   Base::data(),
                                   Base::size() * sizeof(T),
                                   hipMemcpyHostToDevice,
                                   syncContext->copyStream));
#else
      // TODO: assert trivially copyable
      memcpy(deviceData.data(), Base::data(), Base::size() * sizeof(T));
#endif
      updated = false;
    }
    return deviceData.data();
  }

  SyncContext::SP syncContext;

  std::vector<DeviceObjectHandle> freeHandles;
  DeviceArray<T> deviceData;
  bool updated = true;

  std::mutex mtx;
};

} // namespace visionaray
