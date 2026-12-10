# SPDX-FileCopyrightText: Copyright (c) 2026 zozo
# SPDX-License-Identifier: Apache-2.0

# Entered when PKG_holoscan_yolo26 is ON, as `holoscan package holoscan-yolo26` sets it.
# Writes ${CMAKE_BINARY_DIR}/pkg/CPackConfig-holoscan-yolo26.cmake, which packages
# everything the module installs.
include("${PROJECT_SOURCE_DIR}/cmake/holohub_configure_deb.cmake")

# The SDK's own packages for the components the library links, from the SDK minor release it
# is built against up to the next one (cmake/holoscan_sdk_pin.cmake).
# HoloInfer comes with the inference component.
holoscan_sdk_debian_depends(_depends ${HOLOSCAN_YOLO26_HOLOSCAN_COMPONENTS})
holohub_configure_deb(
  NAME "holoscan-yolo26"
  DESCRIPTION "${PROJECT_DESCRIPTION}"
  VERSION "${PROJECT_VERSION}"
  VENDOR "zozo"
  CONTACT "zozo <snknitheesh@gmail.com>"
  DEPENDS "${_depends}"
)
