# SPDX-FileCopyrightText: Copyright (c) 2026 zozo
# SPDX-License-Identifier: Apache-2.0

# Entered when PKG_holoscan_sam3 is ON, as `holoscan package holoscan-sam3` sets it.
# Writes ${CMAKE_BINARY_DIR}/pkg/CPackConfig-holoscan-sam3.cmake, which packages
# everything the module installs.
include("${PROJECT_SOURCE_DIR}/cmake/holohub_configure_deb.cmake")

# The SDK's own packages for the components the library links, from the SDK minor release it
# is built against up to the next one (cmake/holoscan_sdk_pin.cmake).
# HoloInfer comes with the inference component.
holoscan_sdk_debian_depends(_depends ${HOLOSCAN_SAM3_HOLOSCAN_COMPONENTS})
# The package's Homepage field; CPack reads it when holohub_configure_deb() includes it.
set(
  CPACK_DEBIAN_PACKAGE_HOMEPAGE
  "https://github.com/snknitheesh/holoscan-zozo-modules/tree/main/modules/sam3"
)
holohub_configure_deb(
  NAME "holoscan-sam3"
  DESCRIPTION "${PROJECT_DESCRIPTION}"
  VERSION "${PROJECT_VERSION}"
  VENDOR "zozo"
  CONTACT "zozo <snknitheesh@gmail.com>"
  DEPENDS "${_depends}"
)
