# Copyright 2023-2026 Stefan Zellmann
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.23)

set(CMAKE_BUILD_TYPE_INIT Release)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Establish project

project(anari_library_visionaray LANGUAGES C CXX)

include(GNUInstallDirs)
include(cmake/SetTargetArch.cmake)

# build external libraries

add_subdirectory(external)

# note: we're often tracking the most recent changes from ANARI-SDK
# (on branch "next_release")
find_package(anari 0.15.0 REQUIRED)
find_package(visionaray 0.7.0 REQUIRED)

option(ANARI_VISIONARAY_ENABLE_CUDA "Compile the CUDA device" OFF)
set(cuda ${ANARI_VISIONARAY_ENABLE_CUDA})
if (cuda)
  enable_language(CUDA)
  find_package(CUDAToolkit)
endif()

option(ANARI_VISIONARAY_ENABLE_HIP "Compile the HIP device" OFF)
set(hip ${ANARI_VISIONARAY_ENABLE_HIP})
if (hip)
  enable_language(HIP)
  find_package(hip)
endif()

option(ANARI_VISIONARAY_ENABLE_OWL "Compile the OWL device" OFF)
set(owl ${ANARI_VISIONARAY_ENABLE_OWL})
if (owl)
  find_package(owl REQUIRED CONFIG)
  if (NOT OWL_IS_FAKE)
    # OWL on OptiX: the OWL device reuses the CUDA device's code
    enable_language(CUDA)
    find_package(CUDAToolkit)
  endif()
  include(cmake/OwlEmbedPrograms.cmake)
endif()

option(ANARI_VISIONARAY_ENABLE_NANOVDB "Enable NanoVDB spatial field type" ON)
set(nanovdb ${ANARI_VISIONARAY_ENABLE_NANOVDB})

set(ANARI_VISIONARAY_LIBRARY_NAME visionaray CACHE STRING
  "ANARI library name: filename libanari_library_<name>.so and entrypoint anari_library_<name>_new_library")
if(NOT ANARI_VISIONARAY_LIBRARY_NAME MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
  message(FATAL_ERROR
    "ANARI_VISIONARAY_LIBRARY_NAME must be a valid C identifier (it is pasted into a symbol name): '${ANARI_VISIONARAY_LIBRARY_NAME}'")
endif()

set(ANARI_VISIONARAY_CUDA_LIBRARY_NAME visionaray_cuda CACHE STRING
  "ANARI library name: filename libanari_library_<name>.so and entrypoint anari_library_<name>_new_library")
if(NOT ANARI_VISIONARAY_CUDA_LIBRARY_NAME MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
  message(FATAL_ERROR
    "ANARI_VISIONARAY_CUDA_LIBRARY_NAME must be a valid C identifier (it is pasted into a symbol name): '${ANARI_VISIONARAY_CUDA_LIBRARY_NAME}'")
endif()

set(ANARI_VISIONARAY_HIP_LIBRARY_NAME visionaray_hip CACHE STRING
  "ANARI library name: filename libanari_library_<name>.so and entrypoint anari_library_<name>_new_library")
if(NOT ANARI_VISIONARAY_HIP_LIBRARY_NAME MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
  message(FATAL_ERROR
    "ANARI_VISIONARAY_HIP_LIBRARY_NAME must be a valid C identifier (it is pasted into a symbol name): '${ANARI_VISIONARAY_HIP_LIBRARY_NAME}'")
endif()

set(ANARI_VISIONARAY_OWL_LIBRARY_NAME visionaray_owl CACHE STRING
  "ANARI library name: filename libanari_library_<name>.so and entrypoint anari_library_<name>_new_library")
if(NOT ANARI_VISIONARAY_OWL_LIBRARY_NAME MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
  message(FATAL_ERROR
    "ANARI_VISIONARAY_OWL_LIBRARY_NAME must be a valid C identifier (it is pasted into a symbol name): '${ANARI_VISIONARAY_OWL_LIBRARY_NAME}'")
endif()

add_library(${PROJECT_NAME} SHARED)

set_target_properties(${PROJECT_NAME} PROPERTIES
  OUTPUT_NAME anari_library_${ANARI_VISIONARAY_LIBRARY_NAME})

# detect and enable SIMD arch:
set_target_arch(${PROJECT_NAME})

anari_generate_queries(
  DEVICE_TARGET ${PROJECT_NAME}
  CPP_NAMESPACE visionaray
  JSON_DEFINITIONS_FILE ${CMAKE_CURRENT_SOURCE_DIR}/visionaray_device.json
  JSON_ROOT_LOCATION ${CMAKE_CURRENT_SOURCE_DIR}
)

if (cuda)
  add_library(${PROJECT_NAME}_cuda SHARED)
  set_target_properties(${PROJECT_NAME}_cuda PROPERTIES
    OUTPUT_NAME anari_library_${ANARI_VISIONARAY_CUDA_LIBRARY_NAME})
  anari_generate_queries(
    DEVICE_TARGET ${PROJECT_NAME}_cuda
    CPP_NAMESPACE visionaray
    JSON_DEFINITIONS_FILE ${CMAKE_CURRENT_SOURCE_DIR}/visionaray_cuda_device.json
    JSON_ROOT_LOCATION ${CMAKE_CURRENT_SOURCE_DIR}
  )
endif()

if (hip)
  add_library(${PROJECT_NAME}_hip SHARED)
  set_target_properties(${PROJECT_NAME}_hip PROPERTIES
    OUTPUT_NAME anari_library_${ANARI_VISIONARAY_HIP_LIBRARY_NAME})
  anari_generate_queries(
    DEVICE_TARGET ${PROJECT_NAME}_hip
    CPP_NAMESPACE visionaray
    JSON_DEFINITIONS_FILE ${CMAKE_CURRENT_SOURCE_DIR}/visionaray_hip_device.json
    JSON_ROOT_LOCATION ${CMAKE_CURRENT_SOURCE_DIR}
  )
endif()

if (owl)
  add_library(${PROJECT_NAME}_owl SHARED)
  set_target_properties(${PROJECT_NAME}_owl PROPERTIES
    OUTPUT_NAME anari_library_${ANARI_VISIONARAY_OWL_LIBRARY_NAME})
  anari_generate_queries(
    DEVICE_TARGET ${PROJECT_NAME}_owl
    CPP_NAMESPACE visionaray
    JSON_DEFINITIONS_FILE ${CMAKE_CURRENT_SOURCE_DIR}/visionaray_owl_device.json
    JSON_ROOT_LOCATION ${CMAKE_CURRENT_SOURCE_DIR}
  )
endif()

set(SOURCES
    camera/Camera.cpp
    camera/Matrix.cpp
    camera/Omnidirectional.cpp
    camera/Orthographic.cpp
    camera/Perspective.cpp
    camera/Realistic.cpp
    renderer/Pathtrace.cpp
    renderer/Raycast.cpp
    renderer/Renderer.cpp
    scene/light/Light.cpp
    scene/light/Directional.cpp
    scene/light/HDRI.cpp
    scene/light/Point.cpp
    scene/light/Quad.cpp
    scene/light/Spot.cpp
    scene/surface/geometry/BezierCurve.cpp
    scene/surface/geometry/Cone.cpp
    scene/surface/geometry/Cylinder.cpp
    scene/surface/geometry/Geometry.cpp
    scene/surface/geometry/ISOSurface.cpp
    scene/surface/geometry/Quad.cpp
    scene/surface/geometry/Sphere.cpp
    scene/surface/geometry/Triangle.cpp
    scene/surface/material/sampler/Image1D.cpp
    scene/surface/material/sampler/Image2D.cpp
    scene/surface/material/sampler/Image3D.cpp
    scene/surface/material/sampler/PrimitiveSampler.cpp
    scene/surface/material/sampler/Sampler.cpp
    scene/surface/material/sampler/TransformSampler.cpp
    scene/surface/material/sampler/VolumeSampler.cpp
    scene/surface/material/Material.cpp
    scene/surface/material/Matte.cpp
    scene/surface/material/PBM.cpp
    scene/surface/Surface.cpp
    scene/volume/spatial_field/Connectivity.cpp
    scene/volume/spatial_field/SpatialField.cpp
    scene/volume/spatial_field/StructuredRegularField.cpp
    scene/volume/GaussianSplat.cpp
    scene/volume/TransferFunction1D.cpp
    scene/volume/Volume.cpp
    scene/Group.cpp
    scene/Instance.cpp
    scene/MotionTransform.cpp
    scene/World.cpp
    Object.cpp
    SyncContext.cpp
    TimeStamp.cpp
    VisionarayDevice.cpp
    VisionarayGlobalState.cpp
    VisionarayLibrary.cpp
)

target_sources(${PROJECT_NAME} PRIVATE ${SOURCES})
target_sources(${PROJECT_NAME} PRIVATE
  frame/Frame.cpp
  renderer/Pathtrace_impl.cpp
  renderer/Raycast_impl.cpp
  scene/volume/spatial_field/BlockStructuredField.cpp
  scene/volume/spatial_field/GridAccel.cpp
  scene/volume/spatial_field/UnstructuredField.cpp
  scene/VisionarayScene.cpp
)
set_source_files_properties(VisionarayLibrary.cpp PROPERTIES
  COMPILE_DEFINITIONS ANARI_VISIONARAY_LIBRARY_NAME=${ANARI_VISIONARAY_LIBRARY_NAME})
if(WIN32)
  target_compile_definitions(${PROJECT_NAME} PRIVATE _USE_MATH_DEFINES)
endif()

if (nanovdb)
  target_sources(${PROJECT_NAME} PRIVATE scene/volume/spatial_field/NanoVDBField.cpp)
  target_compile_definitions(${PROJECT_NAME} PRIVATE WITH_NANOVDB=1)
  target_link_libraries(${PROJECT_NAME} PRIVATE
    $<BUILD_INTERFACE:vsnray_nanovdb>)
endif()

include(GenerateExportHeader)
generate_export_header(${PROJECT_NAME}
  EXPORT_MACRO_NAME "VISIONARAY_DEVICE_INTERFACE"
)

target_link_libraries(${PROJECT_NAME} PUBLIC
    visionaray::visionaray anari::anari anari::helium)

target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
)

# Enable multi-processor compilation for MSVC
if(MSVC)
  target_compile_options(${PROJECT_NAME} PRIVATE /MP)
endif()

if (cuda)
# set_target_properties(${PROJECT_NAME}_cuda PROPERTIES CUDA_ARCHITECTURES "all-major")
  set_target_properties(${PROJECT_NAME}_cuda PROPERTIES CUDA_ARCHITECTURES "native")

  target_sources(${PROJECT_NAME}_cuda PRIVATE ${SOURCES})
  target_sources(${PROJECT_NAME}_cuda PRIVATE
    frame/Frame.cu
    renderer/Pathtrace_impl.cu
    renderer/Raycast_impl.cu
    scene/volume/spatial_field/BlockStructuredField.cu
    scene/volume/spatial_field/GridAccel.cu
    scene/volume/spatial_field/UnstructuredField.cu
    scene/VisionarayScene.cu
  )
  set_source_files_properties(
    frame/Frame.cu
    renderer/Pathtrace_impl.cu
    renderer/Raycast_impl.cu
    scene/volume/spatial_field/BlockStructuredField.cu
    scene/volume/spatial_field/GridAccel.cu
    scene/volume/spatial_field/UnstructuredField.cu
    scene/VisionarayScene.cu
    PROPERTIES COMPILE_FLAGS "--extended-lambda --expt-relaxed-constexpr"
  )
  set_source_files_properties(VisionarayLibrary.cpp PROPERTIES
    COMPILE_DEFINITIONS ANARI_VISIONARAY_CUDA_LIBRARY_NAME=${ANARI_VISIONARAY_CUDA_LIBRARY_NAME})
  target_compile_definitions(${PROJECT_NAME}_cuda PRIVATE WITH_CUDA=1)
  if(WIN32)
    target_compile_definitions(${PROJECT_NAME}_cuda PRIVATE _USE_MATH_DEFINES)
  endif()
  if (nanovdb)
    target_sources(${PROJECT_NAME}_cuda PRIVATE
        scene/volume/spatial_field/NanoVDBField.cu)
    set_source_files_properties(
      scene/volume/spatial_field/NanoVDBField.cu
      PROPERTIES COMPILE_FLAGS "--extended-lambda --expt-relaxed-constexpr"
    )
    target_link_libraries(${PROJECT_NAME}_cuda PRIVATE
      $<BUILD_INTERFACE:vsnray_nanovdb>)
    target_compile_definitions(${PROJECT_NAME}_cuda PRIVATE WITH_NANOVDB=1)
  endif()

  generate_export_header(${PROJECT_NAME}_cuda
    EXPORT_MACRO_NAME "VISIONARAY_DEVICE_INTERFACE"
  )

  target_link_libraries(${PROJECT_NAME}_cuda PUBLIC
      visionaray::visionaray anari::anari anari::helium)

  if (TARGET CUDA::cudart)
    target_link_libraries(${PROJECT_NAME}_cuda PUBLIC CUDA::cudart)
  endif()

  target_include_directories(${PROJECT_NAME}_cuda PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
  )

  # Note: /MP flag is not compatible with CUDA compilation
  # Parallel compilation is handled by MSBuild at the project level
endif()

if (hip)
  target_sources(${PROJECT_NAME}_hip PRIVATE ${SOURCES})
  target_sources(${PROJECT_NAME}_hip PRIVATE
    frame/Frame.hip
    renderer/Pathtrace_impl.hip
    renderer/Raycast_impl.hip
    scene/volume/spatial_field/BlockStructuredField.hip
    scene/volume/spatial_field/GridAccel.hip
    scene/volume/spatial_field/UnstructuredField.hip
    scene/VisionarayScene.hip
  )
  set_source_files_properties(VisionarayLibrary.cpp PROPERTIES
    COMPILE_DEFINITIONS ANARI_VISIONARAY_HIP_LIBRARY_NAME=${ANARI_VISIONARAY_HIP_LIBRARY_NAME})
  target_compile_definitions(${PROJECT_NAME}_hip PRIVATE WITH_HIP=1)
  if(WIN32)
    target_compile_definitions(${PROJECT_NAME}_hip PRIVATE _USE_MATH_DEFINES)
  endif()
  if (nanovdb)
    target_sources(${PROJECT_NAME}_hip PRIVATE
        scene/volume/spatial_field/NanoVDBField.hip)
    target_link_libraries(${PROJECT_NAME}_hip
      $<BUILD_INTERFACE:vsnray_nanovdb>)
    target_compile_definitions(${PROJECT_NAME}_hip PRIVATE WITH_NANOVDB=1)
  endif()

  target_link_libraries(${PROJECT_NAME}_hip
      visionaray::visionaray anari::anari anari::helium)

  if (TARGET hip::host)
    target_link_libraries(${PROJECT_NAME}_hip hip::host)
  endif()

  generate_export_header(${PROJECT_NAME}_hip
    EXPORT_MACRO_NAME "VISIONARAY_DEVICE_INTERFACE"
  )

  target_include_directories(${PROJECT_NAME}_hip PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
  )
endif()

if (owl)
  # The OWL device builds on the CUDA device's code when OWL runs on
  # OptiX, and on the CPU device's code otherwise (OWL_IS_FAKE). Note
  # that set_target_arch() is not used: its SIMD definitions change the
  # data layouts that host and device programs share.
  target_sources(${PROJECT_NAME}_owl PRIVATE ${SOURCES})
  if (NOT OWL_IS_FAKE)
    set(OWL_DEVICE_SOURCES
      frame/Frame.cu
      renderer/Pathtrace_impl.cu
      renderer/Raycast_impl.cu
      scene/volume/spatial_field/BlockStructuredField.cu
      scene/volume/spatial_field/GridAccel.cu
      scene/volume/spatial_field/UnstructuredField.cu
      scene/VisionarayScene.cu
    )
    if (nanovdb)
      list(APPEND OWL_DEVICE_SOURCES scene/volume/spatial_field/NanoVDBField.cu)
    endif()
    set_source_files_properties(${OWL_DEVICE_SOURCES}
      PROPERTIES COMPILE_FLAGS "--extended-lambda --expt-relaxed-constexpr"
    )
    set_target_properties(${PROJECT_NAME}_owl PROPERTIES CUDA_ARCHITECTURES "native")
  else()
    set(OWL_DEVICE_SOURCES
      frame/Frame.cpp
      renderer/Pathtrace_impl.cpp
      renderer/Raycast_impl.cpp
      scene/volume/spatial_field/BlockStructuredField.cpp
      scene/volume/spatial_field/GridAccel.cpp
      scene/volume/spatial_field/UnstructuredField.cpp
      scene/VisionarayScene.cpp
    )
    if (nanovdb)
      list(APPEND OWL_DEVICE_SOURCES scene/volume/spatial_field/NanoVDBField.cpp)
    endif()
  endif()
  target_sources(${PROJECT_NAME}_owl PRIVATE ${OWL_DEVICE_SOURCES})

  # Definitions and include directories shared by host and device programs
  add_library(${PROJECT_NAME}_owl_config INTERFACE)
  target_compile_definitions(${PROJECT_NAME}_owl_config INTERFACE WITH_OWL=1)
  if (NOT OWL_IS_FAKE)
    target_compile_definitions(${PROJECT_NAME}_owl_config INTERFACE WITH_CUDA=1)
  endif()
  if (nanovdb)
    target_compile_definitions(${PROJECT_NAME}_owl_config INTERFACE WITH_NANOVDB=1)
  endif()
  if(WIN32)
    target_compile_definitions(${PROJECT_NAME}_owl_config INTERFACE _USE_MATH_DEFINES)
  endif()
  target_include_directories(${PROJECT_NAME}_owl_config INTERFACE
    ${PROJECT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
  )

  set(OWL_PROGRAMS_LINK_LIBRARIES
    ${PROJECT_NAME}_owl_config visionaray::visionaray anari::helium)
  if (nanovdb)
    list(APPEND OWL_PROGRAMS_LINK_LIBRARIES vsnray_nanovdb)
  endif()
  vsnray_owl_embed_programs(
    OUTPUT_TARGET ${PROJECT_NAME}_owl_programs
    SOURCES DeviceBVH_optix.cu renderer/Pathtrace_optix.cu renderer/Raycast_optix.cu
    LINK_LIBRARIES ${OWL_PROGRAMS_LINK_LIBRARIES}
  )

  target_compile_definitions(${PROJECT_NAME}_owl PRIVATE
    ANARI_VISIONARAY_OWL_LIBRARY_NAME=${ANARI_VISIONARAY_OWL_LIBRARY_NAME})

  generate_export_header(${PROJECT_NAME}_owl
    EXPORT_MACRO_NAME "VISIONARAY_DEVICE_INTERFACE"
  )

  target_link_libraries(${PROJECT_NAME}_owl PRIVATE
    ${PROJECT_NAME}_owl_config ${PROJECT_NAME}_owl_programs)
  target_link_libraries(${PROJECT_NAME}_owl PUBLIC
    visionaray::visionaray anari::anari anari::helium owl::owl)
  if (nanovdb)
    target_link_libraries(${PROJECT_NAME}_owl PRIVATE
      $<BUILD_INTERFACE:vsnray_nanovdb>)
  endif()
  if (NOT OWL_IS_FAKE AND TARGET CUDA::cudart)
    target_link_libraries(${PROJECT_NAME}_owl PUBLIC CUDA::cudart)
  endif()

  target_include_directories(${PROJECT_NAME}_owl PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
  )

  if(MSVC AND OWL_IS_FAKE)
    target_compile_options(${PROJECT_NAME}_owl PRIVATE /MP)
  endif()
endif()

## Sample viewer ##

option(ANARI_VISIONARAY_ENABLE_VIEWER "Compile the sample viewer application" OFF)
if (ANARI_VISIONARAY_ENABLE_VIEWER)
  find_package(Boost CONFIG COMPONENTS filesystem iostreams system)
  add_executable(visionaraySampleViewer)
  target_sources(visionaraySampleViewer PRIVATE
    apps/viewer.cpp
    apps/AnariCamera.cpp
  )
  target_link_libraries(visionaraySampleViewer visionaray::visionaray_common anari::anari)
  target_compile_definitions(visionaraySampleViewer
    PRIVATE
      DATA_PATH="${CMAKE_CURRENT_SOURCE_DIR}/apps/data"
  )
endif()

## Installation ##

set(DEVICE_LIBS ${PROJECT_NAME})
if (cuda)
  set(DEVICE_LIBS ${DEVICE_LIBS} ${PROJECT_NAME}_cuda)
endif()
if (hip)
  set(DEVICE_LIBS ${DEVICE_LIBS} ${PROJECT_NAME}_hip)
endif()
if (owl)
  set(DEVICE_LIBS ${DEVICE_LIBS} ${PROJECT_NAME}_owl)
endif()

install(TARGETS ${DEVICE_LIBS}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
