# SPDX-FileCopyrightText: Copyright (c) 2026 zozo
# SPDX-License-Identifier: Apache-2.0

# Entered when PKG_holoscan_mono_depth is ON, as `holoscan package holoscan-mono-depth` sets it.
# Writes ${CMAKE_BINARY_DIR}/pkg/CPackConfig-holoscan-mono-depth.cmake, which packages
# everything the module installs.
include("${PROJECT_SOURCE_DIR}/cmake/holohub_configure_deb.cmake")

# The SDK's own packages for the components the library links, from the SDK minor release it
# is built against up to the next one (cmake/holoscan_sdk_pin.cmake).
# HoloInfer comes with the inference component. "holoscan-messages" is the messages module's,
# whose camera info the metric outputs carry: 1.x only, as the CMake package finds it
# (SameMajorVersion) and the library links its major version's soname.
holoscan_sdk_debian_depends(_depends core sensor_io inference)
holohub_configure_deb(
  NAME "holoscan-mono-depth"
  DESCRIPTION "${PROJECT_DESCRIPTION}"
  VERSION "${PROJECT_VERSION}"
  VENDOR "zozo"
  CONTACT "zozo <snknitheesh@gmail.com>"
  DEPENDS "${_depends}, holoscan-messages (>= 1.0.0), holoscan-messages (<< 2)"
)
