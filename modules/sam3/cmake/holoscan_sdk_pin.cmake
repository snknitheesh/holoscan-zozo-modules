# SPDX-FileCopyrightText: Copyright (c) 2026 zozo
# SPDX-License-Identifier: Apache-2.0
#
# The Holoscan SDK minor release this module is built against, for its installed CMake package
# and its Debian package. Include it after find_package(holoscan) and find_package(CUDAToolkit).
#
# A module's library builds the SDK's inline types (the tensor specs it declares on its ports,
# among them) into its own code, and their layout may change from one SDK minor release to the
# next, while the SDK's libraries keep the soname of its major release and its CMake package
# accepts any newer version. So the module is only used with the SDK minor release it was built
# against, and both bounds come from the SDK found here, never typed by hand:
#
#   HOLOSCAN_SDK_VERSION               <major>.<minor>, which the package config passes to
#                                      find_dependency(holoscan ...)
#   HOLOSCAN_SDK_NEXT_MINOR_VERSION    <major>.<minor + 1>, which the package config refuses
#   holoscan_sdk_debian_depends(<variable> <component>...)
#                                      sets <variable> to the Debian Depends on the SDK packages
#                                      that provide the SDK components: at least the version
#                                      built against, and before the next minor release
#
# Every module of this collection carries the same copy of this file.

if(NOT DEFINED holoscan_VERSION_MAJOR OR NOT DEFINED holoscan_VERSION_MINOR)
  message(FATAL_ERROR "holoscan_sdk_pin.cmake: include it after find_package(holoscan)")
endif()
math(EXPR _holoscan_sdk_next_minor "${holoscan_VERSION_MINOR} + 1")
# The package config checks the upper bound itself: find_dependency() with a version range works
# with the SDK's version file, but the SDK's config then warns every consumer that it does not
# support ranges.
set(HOLOSCAN_SDK_VERSION "${holoscan_VERSION_MAJOR}.${holoscan_VERSION_MINOR}")
set(HOLOSCAN_SDK_NEXT_MINOR_VERSION "${holoscan_VERSION_MAJOR}.${_holoscan_sdk_next_minor}")
unset(_holoscan_sdk_next_minor)

# The SDK's Debian packages, one per component, are named for the CUDA major release they are
# built with: holoscan-core-cuda-13 has core, sensor_io and the rest of the SDK's core
# libraries; the development packages of inference and visualization bring their libraries.
function(holoscan_sdk_debian_depends variable)
  if(NOT DEFINED CUDAToolkit_VERSION_MAJOR)
    message(FATAL_ERROR "holoscan_sdk_debian_depends: find_package(CUDAToolkit) first")
  endif()
  set(_suffix "cuda-${CUDAToolkit_VERSION_MAJOR}")
  set(_packages "")
  foreach(_component IN LISTS ARGN)
    if(_component STREQUAL "core" OR _component STREQUAL "sensor_io")
      list(APPEND _packages "holoscan-core-${_suffix}")
    elseif(_component STREQUAL "inference" OR _component STREQUAL "visualization")
      list(APPEND _packages "libholoscan-${_component}-dev-${_suffix}")
    else()
      message(FATAL_ERROR "holoscan_sdk_debian_depends: no Debian package for ${_component}")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES _packages)
  set(_depends "")
  foreach(_package IN LISTS _packages)
    list(
      APPEND _depends
      "${_package} (>= ${holoscan_VERSION})"
      "${_package} (<< ${HOLOSCAN_SDK_NEXT_MINOR_VERSION}~)"
    )
  endforeach()
  list(JOIN _depends ", " _depends)
  set(${variable} "${_depends}" PARENT_SCOPE)
endfunction()
