# SPDX-FileCopyrightText: Copyright (c) 2026 zozo
# SPDX-License-Identifier: Apache-2.0

# Entered when PKG_holoscan_foundation_stereo is ON, as `holoscan package
# holoscan-foundation-stereo` sets it. Writes
# ${CMAKE_BINARY_DIR}/pkg/CPackConfig-holoscan-foundation-stereo.cmake, which packages everything
# the module installs. It contains no model.
include("${PROJECT_SOURCE_DIR}/cmake/holohub_configure_deb.cmake")

# The SDK's own packages for the components the library links, from the SDK minor release it
# is built against up to the next one (cmake/holoscan_sdk_pin.cmake).
# HoloInfer comes with the inference component; holoscan-messages 1.x is this collection's
# camera info messages.
holoscan_sdk_debian_depends(_depends core sensor_io inference)
holohub_configure_deb(
  NAME "holoscan-foundation-stereo"
  DESCRIPTION "${PROJECT_DESCRIPTION}"
  VERSION "${PROJECT_VERSION}"
  VENDOR "zozo"
  CONTACT "zozo <snknitheesh@gmail.com>"
  DEPENDS "${_depends}, holoscan-messages (>= 1.0.0), holoscan-messages (<< 2)"
)
