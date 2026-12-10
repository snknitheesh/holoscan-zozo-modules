# SPDX-FileCopyrightText: Copyright (c) 2026 zozo
# SPDX-License-Identifier: Apache-2.0

# Entered when PKG_holoscan_stereo_disparity is ON, as `holoscan package
# holoscan-stereo-disparity` sets it. Writes
# ${CMAKE_BINARY_DIR}/pkg/CPackConfig-holoscan-stereo-disparity.cmake, which packages
# everything the module installs.
include("${PROJECT_SOURCE_DIR}/cmake/holohub_configure_deb.cmake")

# The SDK's own packages for the components the library links, from the SDK minor release it
# is built against up to the next one (cmake/holoscan_sdk_pin.cmake).
# holoscan-messages 1.x is this collection's camera info messages; libnvvpi4 is VPI 4's
# runtime, 4.1 or later, from NVIDIA's Jetson package repository.
holoscan_sdk_debian_depends(_depends core sensor_io)
holohub_configure_deb(
  NAME "holoscan-stereo-disparity"
  DESCRIPTION "${PROJECT_DESCRIPTION}"
  VERSION "${PROJECT_VERSION}"
  VENDOR "zozo"
  CONTACT "zozo <snknitheesh@gmail.com>"
  DEPENDS "${_depends}, holoscan-messages (>= 1.0.0), holoscan-messages (<< 2), libnvvpi4 (>= 4.1)"
)
