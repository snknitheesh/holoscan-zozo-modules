# SPDX-FileCopyrightText: Copyright (c) 2026 zozo
# SPDX-License-Identifier: Apache-2.0

# Entered when PKG_holoscan_fiducials is ON, as `holoscan package holoscan-fiducials` sets it.
# Writes ${CMAKE_BINARY_DIR}/pkg/CPackConfig-holoscan-fiducials.cmake, which packages
# everything the module installs.
include("${PROJECT_SOURCE_DIR}/cmake/holohub_configure_deb.cmake")

# The SDK's own packages for the components the library links, from the SDK minor release it
# is built against up to the next one (cmake/holoscan_sdk_pin.cmake).
# holoscan-messages 1.x is this collection's camera info messages.
holoscan_sdk_debian_depends(_depends ${HOLOSCAN_FIDUCIALS_HOLOSCAN_COMPONENTS})
holohub_configure_deb(
  NAME "holoscan-fiducials"
  DESCRIPTION "${PROJECT_DESCRIPTION}"
  VERSION "${PROJECT_VERSION}"
  VENDOR "zozo"
  CONTACT "zozo <snknitheesh@gmail.com>"
  DEPENDS "${_depends}, holoscan-messages (>= 1.0.0), holoscan-messages (<< 2)"
)
