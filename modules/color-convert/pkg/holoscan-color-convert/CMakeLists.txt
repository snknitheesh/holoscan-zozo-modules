# SPDX-FileCopyrightText: Copyright (c) 2026 zozo
# SPDX-License-Identifier: Apache-2.0

# Entered when PKG_holoscan_color_convert is ON, as `holoscan package holoscan-color-convert`
# sets it. Writes ${CMAKE_BINARY_DIR}/pkg/CPackConfig-holoscan-color-convert.cmake, which
# packages everything the module installs.
include("${PROJECT_SOURCE_DIR}/cmake/holohub_configure_deb.cmake")

# The SDK's own packages for the components the library links, from the SDK minor release it
# is built against up to the next one (cmake/holoscan_sdk_pin.cmake).
# holoscan-messages 1.x is this collection's camera info messages.
holoscan_sdk_debian_depends(_depends core sensor_io)
string(APPEND _depends ", holoscan-messages (>= 1.0.0), holoscan-messages (<< 2)")
if(HOLOSCAN_COLOR_CONVERT_VPI)
  string(APPEND _depends ", libnvvpi4 (>= 4.0)")
endif()

holohub_configure_deb(
  NAME "holoscan-color-convert"
  DESCRIPTION "${PROJECT_DESCRIPTION}"
  VERSION "${PROJECT_VERSION}"
  VENDOR "zozo"
  CONTACT "zozo <snknitheesh@gmail.com>"
  DEPENDS "${_depends}"
)
