# SPDX-FileCopyrightText: Copyright (c) 2026 zozo
# SPDX-License-Identifier: Apache-2.0

# The module's full suite. Everything but the host tests needs the SDK, CUDA and a GPU; the codec
# tests skip (exit 77) where no backend can encode and decode, saying why, except in CI
# (HOLOSCAN_CI_PLATFORM set), where the lane's backend must work. The real-data test reads
# $HOLOSCAN_TEST_DATA and skips without it.

# The reordered test streams (see data/make_reordered_streams.sh).
set(_data "HOLOSCAN_CODEC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\"")

add_executable(codec_test codec_test.cpp)
target_link_libraries(codec_test PRIVATE holoscan::codec)
target_compile_definitions(codec_test PRIVATE ${_data})

add_executable(codec_operator_test operator_test.cpp)
target_link_libraries(codec_operator_test PRIVATE holoscan::codec holoscan::testing)
target_compile_definitions(codec_operator_test PRIVATE ${_data})

add_executable(codec_real_data_test real_data_test.cpp)
target_link_libraries(codec_real_data_test PRIVATE holoscan::codec)

# The front end over fake backends that time out and hang on demand (fault_test.cpp): the
# module's sources without the hardware backends, which the test replaces.
set(_module "${CMAKE_CURRENT_SOURCE_DIR}/..")
add_executable(
  codec_fault_test
  fault_test.cpp
  "${_module}/src/bitstream.cpp"
  "${_module}/src/codec_types.cpp"
  "${_module}/src/color_convert.cu"
  "${_module}/src/image_input.cpp"
  "${_module}/src/test_video.cpp"
  "${_module}/src/video_codec.cpp"
  "${_module}/src/video_decoder_op.cpp"
  "${_module}/src/video_encoder_op.cpp"
)
target_compile_features(codec_fault_test PRIVATE cxx_std_20 cuda_std_20)
# The test interposes CUDA runtime functions, which needs the shared runtime.
set_target_properties(codec_fault_test PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
target_include_directories(
  codec_fault_test
  PRIVATE "${_module}/include" "${_module}/src" "${_generated_include_dir}"
)
target_link_libraries(
  codec_fault_test
  PRIVATE holoscan::core holoscan::sensor_io holoscan::testing CUDA::cudart holoscan_codec_schema
)

add_test(NAME codec_round_trip COMMAND codec_test)
add_test(NAME codec_faults COMMAND codec_fault_test)
add_test(NAME codec_faults_hung_engine COMMAND codec_fault_test hung)
# Probing with no GPU visible (the fakes stand for backends that would otherwise work).
add_test(NAME codec_faults_no_gpu COMMAND codec_fault_test no-gpu)
set_tests_properties(
  codec_faults_no_gpu
  PROPERTIES LABELS "codec;gpu" TIMEOUT 300 ENVIRONMENT "CUDA_VISIBLE_DEVICES="
)
add_test(NAME codec_operators COMMAND codec_operator_test)
add_test(NAME codec_real_data COMMAND codec_real_data_test)
set_tests_properties(
  codec_round_trip
  codec_operators
  codec_real_data
  codec_faults
  codec_faults_hung_engine
  PROPERTIES LABELS "codec;gpu" TIMEOUT 900 SKIP_RETURN_CODE 77
)

# The SDK-free tests, which the hosted CI job also builds on their own.
add_subdirectory(host)
