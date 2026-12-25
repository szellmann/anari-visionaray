# Copyright 2023-2026 Stefan Zellmann
# SPDX-License-Identifier: Apache-2.0

# vsnray_owl_embed_programs(OUTPUT_TARGET <target>
#                           SOURCES <file>...
#                           LINK_LIBRARIES <lib>...)
#
# Compiles OWL device programs and embeds them in the static library
# <target>, as OWL's embed_ptx() does: for each source file <name>.cu,
# host code gets the module to pass to owlModuleCreate() as
#
#   extern "C" char <name>_ptx[];
#
# LINK_LIBRARIES pass include directories and compile definitions on to
# the device code.
#
# Requires find_package(owl). If the owl package sets OWL_IS_FAKE, OWL is
# implemented without CUDA, and device programs are compiled with
# fake_owl_compile_and_embed() from that package; otherwise with
# embed_ptx() and nvcc.

function(vsnray_owl_embed_programs)
  cmake_parse_arguments(ARG "" "OUTPUT_TARGET" "SOURCES;LINK_LIBRARIES" ${ARGN})

  # device programs use OWL's device API (and its include directories)
  list(APPEND ARG_LINK_LIBRARIES owl::owl)

  if (NOT OWL_IS_FAKE)
    embed_ptx(
      OUTPUT_TARGET ${ARG_OUTPUT_TARGET}
      PTX_TARGET ${ARG_OUTPUT_TARGET}_ptx
      PTX_LINK_LIBRARIES ${ARG_LINK_LIBRARIES}
      SOURCES ${ARG_SOURCES}
    )
    # as the CUDA device's sources (whose code the programs use)
    target_compile_options(${ARG_OUTPUT_TARGET}_ptx PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda --expt-relaxed-constexpr>)
  else()
    # With fakeOwl's Metal backend, device code may reorder and approximate
    # floating point math (NaNs and infinities still work). The other
    # backends ignore this
    set(FAKE_OWL_METAL_RELAXED_MATH ON)

    set(embeddedFiles)
    set(deviceTargets)
    foreach(source ${ARG_SOURCES})
      get_filename_component(name ${source} NAME_WE)
      get_filename_component(ext ${source} LAST_EXT)
      get_filename_component(source ${source} ABSOLUTE)
      if (ext STREQUAL ".cu")
        # no CUDA compiler: device programs are C++
        set_source_files_properties(${source} PROPERTIES LANGUAGE CXX)
      endif()
      # a macro: sets ${name}_ptx to the embedded file, and targetName
      # to the device code target
      fake_owl_compile_and_embed(${name}_ptx ${source}
        LINK_LIBRARIES ${ARG_LINK_LIBRARIES})
      list(APPEND embeddedFiles ${${name}_ptx})
      list(APPEND deviceTargets ${targetName})
    endforeach()

    add_library(${ARG_OUTPUT_TARGET} STATIC ${embeddedFiles})
    # build the device code first, so that its errors fail the build
    add_dependencies(${ARG_OUTPUT_TARGET} ${deviceTargets})
  endif()

  set_target_properties(${ARG_OUTPUT_TARGET} PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
endfunction()
