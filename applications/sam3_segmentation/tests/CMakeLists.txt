# SPDX-FileCopyrightText: Copyright (c) 2026 zozo
# SPDX-License-Identifier: Apache-2.0

# These tests build with the SDK, and all need a GPU and its driver. None needs a
# download: the module's stub model stands in for SAM 3, and the reporter checks every
# instance against the host reference of the whole pipeline. The tests of the real model
# are skipped (exit 77) unless it has been exported to SAM3_SEGMENTATION_DATA_DIR (see the
# README): the sam3 folder of the test data ($HOLOSCAN_TEST_DATA) when that is set, and
# data/sam3 otherwise. No CI lane has the model. The module's own suite covers the kernels
# and the operators.
if(NOT "$ENV{HOLOSCAN_TEST_DATA}" STREQUAL "")
  set(_sam3_data_dir "$ENV{HOLOSCAN_TEST_DATA}/sam3")
else()
  set(_sam3_data_dir "${PROJECT_SOURCE_DIR}/../../data/sam3")
endif()
set(
  SAM3_SEGMENTATION_DATA_DIR
  "${_sam3_data_dir}"
  CACHE PATH
  "Where prepare_model.py wrote the SAM 3 export, for the real-model tests"
)

add_executable(sam3_segmentation_make_test_images make_test_images.cpp)
target_link_libraries(sam3_segmentation_make_test_images PRIVATE sam3_segmentation_ops CUDA::nvjpeg)
add_library(sam3_segmentation_spawn_thread_preload SHARED spawn_thread_preload.cpp)

# The frames each pairing edge keeps for a source's period and the pairing bound.
add_executable(sam3_segmentation_edges edges_test.cpp)
target_link_libraries(sam3_segmentation_edges PRIVATE sam3_segmentation_ops)
add_test(NAME sam3_segmentation_edges COMMAND sam3_segmentation_edges)

# Runs the demo through run_and_match.cmake, which checks its exit status as well as its
# output: sam3_app_test(<name> <exit status> <output regex> <arguments>...). It runs in
# this directory, where `--model stub` writes the stub model to sam3_stub/ and its engines
# are cached.
set(_run_and_match "${CMAKE_CURRENT_SOURCE_DIR}/run_and_match.cmake")
function(sam3_app_test name status output)
  add_test(
    NAME ${name}
    COMMAND
      ${CMAKE_COMMAND} -DEXPECT_EXIT=${status} "-DEXPECT_OUTPUT=${output}" -P "${_run_and_match}" --
      $<TARGET_FILE:sam3_segmentation> ${ARGN}
  )
endfunction()

# Builds the stub model's engines once, FP16 and FP32, before the tests that run them, so
# that parallel tests (ctest -j) load the cached engines rather than each building and
# writing them at once.
add_test(
  NAME sam3_app_stub_setup
  COMMAND
    sh -c
    "\"$1\" --model stub --count 1 --period-ms 1 && \"$1\" --model stub --count 1 --period-ms 1 --fp16 false"
    sh $<TARGET_FILE:sam3_segmentation>
)
set_tests_properties(sam3_app_stub_setup PROPERTIES FIXTURES_SETUP sam3_stub)

# Synthetic frames with the stub model, every instance checked against the host
# reference: every encoding, GPU and host memory, wide, tall, small and large frames, FP16
# and FP32, text and box prompts, fewer slots than instances, and files written.
set(_stub --model stub --period-ms 5)
set(_checked "failed=0 worst_pixels=0.*verdict=PASS")
sam3_app_test(sam3_app_synthetic 0 "all 20 frames reported.*frames=20/20 prompts=2 instances=40 .*reference: checked=20 ${_checked}"
  ${_stub} --count 20
)
sam3_app_test(sam3_app_bgr8_fp32 0 "frames=20/20 .*reference: checked=20 ${_checked}"
  ${_stub} --count 20 --encoding bgr8 --fp16 false
)
sam3_app_test(sam3_app_rgba8_host 0 "reference: checked=10 ${_checked}"
  ${_stub} --count 10 --encoding rgba8 --host-input true
)
sam3_app_test(sam3_app_bgra8_tall 0 "reference: checked=10 ${_checked}"
  ${_stub} --count 10 --encoding bgra8 --width 720 --height 1280
)
sam3_app_test(sam3_app_small 0 "reference: checked=10 ${_checked}"
  ${_stub} --count 10 --width 64 --height 48
)
sam3_app_test(sam3_app_large 0 "reference: checked=5 ${_checked}"
  ${_stub} --count 5 --width 1920 --height 1080
)
# One side given: the other keeps its default, and the outputs fit both.
sam3_app_test(sam3_app_wide 0 "reference: checked=3 ${_checked}"
  ${_stub} --count 3 --width 2560
)
sam3_app_test(sam3_app_tall 0 "reference: checked=3 ${_checked}"
  ${_stub} --count 3 --height 1440
)
sam3_app_test(sam3_app_box_prompt 0 "prompts=3 instances=30 .*reference: checked=10 ${_checked}"
  ${_stub} --count 10 --box-on triangle
)
sam3_app_test(sam3_app_one_slot 0 "prompts=2 instances=10 .*reference: checked=10 ${_checked}"
  ${_stub} --count 10 --max-instances 1
)
set_tests_properties(
  sam3_app_synthetic
  sam3_app_bgr8_fp32
  sam3_app_rgba8_host
  sam3_app_bgra8_tall
  sam3_app_small
  sam3_app_large
  sam3_app_wide
  sam3_app_tall
  sam3_app_box_prompt
  sam3_app_one_slot
  PROPERTIES FIXTURES_REQUIRED sam3_stub
)

# The real-time path with a consumer slower than the source: the reporter takes the
# newest instances, skipping frames, and still gets the last.
sam3_app_test(sam3_app_realtime_slow_consumer 0
  "frames=[0-9]+/40 .*skipped=[1-9][0-9]* reference: checked=[0-9]+ ${_checked}"
  ${_stub} --count 40 --period-ms 10 --realtime true --report-delay-ms 60
)
# The same with a longer pairing bound, which the edges that pair images keep frames for.
sam3_app_test(sam3_app_realtime_pairing_latency 0
  "frames=[0-9]+/40 .*reference: checked=[0-9]+ ${_checked}"
  ${_stub} --count 40 --period-ms 10 --realtime true --pairing-latency-ms 2000
)
set_tests_properties(
  sam3_app_realtime_slow_consumer
  sam3_app_realtime_pairing_latency
  PROPERTIES FIXTURES_REQUIRED sam3_stub
)

# The real-time path with the GPU far behind the source, slowed by compute-sanitizer's
# memcheck: outputs stay held until the GPU is done with them, so the segmenter skips the
# images it has no output slot for, and the run passes, with the last frame. The test
# requires skipped images, the path it is for. Whether the edges also drop samples depends
# on the platform's timing: on an RTX 5090 they do, while a Jetson Thor run skipped half
# the images with none dropped, so `dropped=` may be absent. Skipped (exit 77) without
# compute-sanitizer.
find_program(SAM3_SEGMENTATION_COMPUTE_SANITIZER compute-sanitizer HINTS "${CUDAToolkit_BIN_DIR}")
add_test(
  NAME sam3_app_realtime_slow_gpu
  COMMAND
    ${CMAKE_COMMAND} -DEXPECT_EXIT=0
    "-DEXPECT_OUTPUT=frames=[0-9]+/100 .* skipped=[1-9][0-9]*.*verdict=PASS"
    "-DSKIP_UNLESS_EXISTS=${SAM3_SEGMENTATION_COMPUTE_SANITIZER}" -P "${_run_and_match}" --
    "${SAM3_SEGMENTATION_COMPUTE_SANITIZER}" --tool memcheck $<TARGET_FILE:sam3_segmentation>
    ${_stub} --count 100 --period-ms 2 --realtime true
)
set_tests_properties(
  sam3_app_realtime_slow_gpu
  PROPERTIES FIXTURES_REQUIRED sam3_stub SKIP_RETURN_CODE 77 TIMEOUT 1200 RUN_SERIAL TRUE
)

# Images with their instances written as files.
set(_images "${CMAKE_CURRENT_BINARY_DIR}/images")
add_test(
  NAME sam3_app_image_dir
  COMMAND
    ${CMAKE_COMMAND} -DEXPECT_EXIT=0 "-DEXPECT_OUTPUT=files_written=3 .*verdict=PASS"
    "-DMAKE_DIRECTORY=${_images}" -P "${_run_and_match}" -- $<TARGET_FILE:sam3_segmentation>
    ${_stub} --count 3 --image-dir "${_images}"
)
set_tests_properties(sam3_app_image_dir PROPERTIES FIXTURES_REQUIRED sam3_stub)

# Image files of the synthetic scene, written by the fixture: a baseline JPEG, a PPM and a
# progressive JPEG, decoded as RGB8 or BGR8, each checked against the reference of the
# pixels the segmenter saw, and its instances printed.
set(_files "${CMAKE_CURRENT_BINARY_DIR}/test_images")
add_test(NAME sam3_app_images_setup COMMAND sam3_segmentation_make_test_images "${_files}")
set_tests_properties(sam3_app_images_setup PROPERTIES FIXTURES_SETUP sam3_images)
sam3_app_test(sam3_app_files 0
  "scene_0\\.jpg: 1280x720, 2 instances: red 0\\.90 \\[[0-9 ]+\\], blue 0\\.80 .*scene_1\\.ppm: 333x500, .*scene_2\\.JPEG: 500x333, .*frames=3/3 .*reference: checked=3 ${_checked}"
  ${_stub} --source files --images "${_files}"
)
sam3_app_test(sam3_app_files_bgr8_loop 0 "frames=7/7 .*reference: checked=7 ${_checked}"
  ${_stub} --source files --images "${_files}" --encoding bgr8 --loop true --count 7
)
sam3_app_test(sam3_app_rejects_count_beyond_files 2 "^error: .*--loop true"
  ${_stub} --source files --images "${_files}" --count 4
)
sam3_app_test(sam3_app_rejects_display_with_files 2 "^error: --display shows rgb8"
  ${_stub} --source files --images "${_files}" --display offscreen
)
set_tests_properties(
  sam3_app_files
  sam3_app_files_bgr8_loop
  PROPERTIES FIXTURES_REQUIRED "sam3_stub;sam3_images"
)
set_tests_properties(
  sam3_app_rejects_count_beyond_files
  sam3_app_rejects_display_with_files
  PROPERTIES FIXTURES_REQUIRED sam3_images
)

# HoloViz renders each image under its instances offscreen, into CUDA memory; with the
# stub model and a still scene, every rendered frame is checked against the known one.
set(_render "${CMAKE_CURRENT_BINARY_DIR}/render.ppm")
sam3_app_test(sam3_app_offscreen 0
  "rendered=[1-9][0-9]* render: checked=[1-9][0-9]* failed=0 .*verdict=PASS"
  ${_stub} --count 20 --period-ms 20 --box-on triangle --display offscreen --render-file "${_render}"
)
# The same in real time, as the camera runs: the segmenter takes the newest frame and the
# display the newest instances, and the last frame arrives.
sam3_app_test(sam3_app_realtime_offscreen 0
  "frames=[0-9]+/40 .*rendered=[1-9][0-9]* render: checked=[1-9][0-9]* failed=0 .*verdict=PASS"
  ${_stub} --count 40 --period-ms 10 --box-on triangle --realtime true --display offscreen
)
set_tests_properties(
  sam3_app_offscreen
  sam3_app_realtime_offscreen
  PROPERTIES FIXTURES_REQUIRED sam3_stub
)

# Prompts typed while it runs: a line it can use, one it cannot, and another it can. Every
# image's instances are checked against the reference for the prompts it was segmented
# with, so an image decoded with prompts half uploaded, or checked or named with the wrong
# ones, fails.
add_test(
  NAME sam3_app_interactive
  COMMAND
    ${CMAKE_COMMAND} -DEXPECT_EXIT=0
    "-DEXPECT_OUTPUT=prompts now: blue.*not in the prompt table.*prompts now: red, blue.*frames=200/200 .*reference: checked=200 failed=0 worst_pixels=0.*verdict=PASS"
    -P "${_run_and_match}" -- sh -c
    "(echo blue && sleep 0.3 && echo green && sleep 0.3 && echo red, blue) | \"$1\" --model stub --count 200 --period-ms 5 --interactive true"
    sh $<TARGET_FILE:sam3_segmentation>
)
# Typing prompts does not turn off the watchdog: a reporter slower than the timeout fails
# the run, which ends with its standard input still open.
add_test(
  NAME sam3_app_interactive_timeout
  COMMAND
    ${CMAKE_COMMAND} -DEXPECT_EXIT=1 "-DEXPECT_OUTPUT=timed out: no result for 1 s.*verdict=FAIL" -P
    "${_run_and_match}" -- sh -c
    "sleep 4 | \"$1\" --model stub --count 3 --period-ms 5 --interactive true --report-delay-ms 2500 --timeout-seconds 1"
    sh $<TARGET_FILE:sam3_segmentation>
)
set_tests_properties(
  sam3_app_interactive
  sam3_app_interactive_timeout
  PROPERTIES FIXTURES_REQUIRED sam3_stub
)

# Files that are no models fail before the run starts, when their engines are built.
set(_junk "${CMAKE_CURRENT_BINARY_DIR}/junk")
file(MAKE_DIRECTORY "${_junk}")
file(WRITE "${_junk}/sam3_encoder.onnx" "not a model")
file(WRITE "${_junk}/sam3_decoder.onnx" "not a model")
file(WRITE "${_junk}/sam3_prompts.bin" "not a table")
sam3_app_test(sam3_app_rejects_junk_table 1 "error: .*prompt table .*sam3_prompts\\.bin: not a prompt table"
  --model "${_junk}" --count 1
)

# Invalid input fails fast with a usage error (exit status 2) instead of starting a run.
sam3_app_test(sam3_app_rejects_unknown_option 2 "^error: unknown option" ${_stub} --colour 1)
sam3_app_test(sam3_app_rejects_no_model 2 "^error: --model is required" --count 1)
sam3_app_test(sam3_app_rejects_missing_model 2 "^error: --model: no sam3_encoder\\.onnx"
  --model "${CMAKE_CURRENT_BINARY_DIR}/missing"
)
sam3_app_test(sam3_app_rejects_verify_files_without_stub 2
  "^error: --verify with image files needs --model stub"
  --model "${_junk}" --source files --images "${CMAKE_CURRENT_SOURCE_DIR}" --verify true
)
sam3_app_test(sam3_app_rejects_bad_box 2 "^error: prompt boxes are" ${_stub} --box 0.5,0.1,0.2,0.4)
sam3_app_test(sam3_app_rejects_box_text 2 "^error: --box requires" ${_stub} --box 0.1,0.2)
sam3_app_test(sam3_app_rejects_no_prompts 2 "^error: 1\\.\\.16 prompts" ${_stub} --prompts " , ")
sam3_app_test(sam3_app_rejects_threshold 2 "^error: score_threshold" ${_stub} --score-threshold 1)
sam3_app_test(sam3_app_rejects_render_file 2 "^error: --render-file needs --display"
  ${_stub} --render-file x.ppm
)
sam3_app_test(sam3_app_rejects_small_frames 2 "^error: synthetic images are" ${_stub} --width 16)
sam3_app_test(sam3_app_rejects_zero_period 2 "^error: --period-ms" ${_stub} --period-ms 0)
sam3_app_test(sam3_app_rejects_pairing_latency 2 "^error: --pairing-latency-ms"
  ${_stub} --pairing-latency-ms 0
)
sam3_app_test(sam3_app_rejects_long_pairing_latency 2 "^error: --pairing-latency-ms must be 1..4000"
  ${_stub} --pairing-latency-ms 4001
)
sam3_app_test(sam3_app_rejects_encoding 2 "^error: --encoding" ${_stub} --encoding mono8)
sam3_app_test(sam3_app_rejects_interactive_verify 2 "^error: --interactive changes"
  --model "${_junk}" --interactive true
)
sam3_app_test(sam3_app_rejects_verify_without_shape 2 "^error: --verify checks SAM 3"
  --model "${_junk}" --prompts cup
)
sam3_app_test(sam3_app_rejects_still_with_files 2 "^error: --still, --realtime"
  ${_stub} --source files --images "${CMAKE_CURRENT_SOURCE_DIR}" --still true
)
sam3_app_test(sam3_app_rejects_image_dir 2 "^error: --image-dir is not a directory"
  ${_stub} --image-dir "${_junk}/sam3_encoder.onnx"
)
sam3_app_test(sam3_app_rejects_missing_camera 2 "^error: cannot open camera /dev/video99"
  ${_stub} --source camera --device /dev/video99
)
sam3_app_test(sam3_app_help 0 "^Usage: .*--model DIR\\|stub" --help)
# Only the plan's verdict: an accepted plan has no warnings, and every lossless graph, the
# ci and demo modes', with files, its images written or a display, runs on one worker.
set(_one_worker "^sam3_segmentation: plan=OK workers=1\n*$")
sam3_app_test(sam3_app_compile_only 0 "${_one_worker}" ${_stub} --compile-only true)
sam3_app_test(sam3_app_unchecked_plan 0 "${_one_worker}"
  ${_stub} --verify false --compile-only true
)
sam3_app_test(sam3_app_image_dir_plan 0 "${_one_worker}"
  ${_stub} --image-dir "${CMAKE_CURRENT_BINARY_DIR}" --compile-only true
)
sam3_app_test(sam3_app_files_plan 0 "${_one_worker}"
  ${_stub} --source files --images "${_files}" --image-dir "${CMAKE_CURRENT_BINARY_DIR}"
  --compile-only true
)
set_tests_properties(sam3_app_files_plan PROPERTIES FIXTURES_REQUIRED sam3_images)
sam3_app_test(sam3_app_window_plan 0 "${_one_worker}"
  ${_stub} --display window --compile-only true
)
sam3_app_test(sam3_app_offscreen_plan 0 "${_one_worker}"
  ${_stub} --display offscreen --compile-only true
)
# The camera's topology, real time with a window, which is left to the automatic
# partitioning; the camera itself needs a device, so synthetic frames stand in for it.
sam3_app_test(sam3_app_realtime_window_plan 0 "^sam3_segmentation: plan=OK workers=[1-9][0-9]*\n*$"
  ${_stub} --realtime true --display window --image-dir "${CMAKE_CURRENT_BINARY_DIR}"
  --compile-only true
)

# A stop request ends the run early with its own verdict, and the warning it leaves is
# shown. The signal goes out once the first frame is written, so the run has started. The
# test sends SIGTERM, as a shell starts background jobs with SIGINT ignored, and its
# script has no semicolons, where CMake would split it.
set(_stopped "${CMAKE_CURRENT_BINARY_DIR}/stopped_images")
add_test(
  NAME sam3_app_stopped
  COMMAND
    ${CMAKE_COMMAND} -DEXPECT_EXIT=1
    "-DEXPECT_OUTPUT=warning RUNTIME_MANAGED_SIGNAL_RECEIVED.*frames=[0-9]+/100000 .*verdict=STOPPED"
    -P "${_run_and_match}" -- sh -c
    "rm -rf \"$2\" && mkdir -p \"$2\" || exit 1
     \"$1\" --model stub --count 100000 --period-ms 10 --width 64 --height 48 --image-dir \"$2\" &
     for i in $(seq 600)
     do
       [ -e \"$2/segment_000001.ppm\" ] && break
       sleep 0.05
     done
     kill -TERM $! && wait $!"
    sh $<TARGET_FILE:sam3_segmentation> "${_stopped}"
)

# Another thread running before main(), as under a profiler or a sanitizer: the run goes
# ahead without managed signal handling, and says so.
add_test(
  NAME sam3_app_without_signal_domain
  COMMAND
    ${CMAKE_COMMAND} -DEXPECT_EXIT=0
    "-DEXPECT_OUTPUT=without managed SIGINT/SIGTERM handling.*verdict=PASS" -P "${_run_and_match}"
    -- ${CMAKE_COMMAND} -E env LD_PRELOAD=$<TARGET_FILE:sam3_segmentation_spawn_thread_preload>
    $<TARGET_FILE:sam3_segmentation> --model stub --count 10 --period-ms 5
)
set_tests_properties(
  sam3_app_stopped
  sam3_app_without_signal_domain
  PROPERTIES FIXTURES_REQUIRED sam3_stub
)

# The real SAM 3 on the synthetic scene: each prompt's best instance must cover its shape
# with an IoU of at least 0.9, by text and by an exemplar box, and rendered offscreen.
# Skipped (exit 77) unless prepare_model.py has written the export. The first run builds
# and caches the engines, which takes minutes, and longer on Jetson Orin and Jetson Thor.
set(_model "${SAM3_SEGMENTATION_DATA_DIR}")
function(sam3_real_test name output)
  add_test(
    NAME ${name}
    COMMAND
      ${CMAKE_COMMAND} -DEXPECT_EXIT=0 "-DEXPECT_OUTPUT=${output}"
      "-DSKIP_UNLESS_EXISTS=${_model}/sam3_encoder.onnx" -P "${_run_and_match}" --
      $<TARGET_FILE:sam3_segmentation> --model "${_model}" ${ARGN}
  )
  set_tests_properties(
    ${name}
    PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600 RUN_SERIAL TRUE
  )
endfunction()
sam3_real_test(sam3_real_synthetic
  "frames=30/30 prompts=3 .*truth: checked=30 failed=0 .*verdict=PASS" --count 30 --period-ms 10
)
sam3_real_test(sam3_real_box
  "frames=10/10 prompts=1 .*truth: checked=10 failed=0 .*verdict=PASS" --count 10 --period-ms 10
  --prompts " " --box-on circle
)
sam3_real_test(sam3_real_offscreen
  "truth: checked=20 failed=0 .*rendered=[1-9][0-9]*\n.*verdict=PASS" --count 20 --period-ms 20
  --display offscreen --render-file "${CMAKE_CURRENT_BINARY_DIR}/render_real.ppm"
)

get_property(_tests DIRECTORY PROPERTY TESTS)
foreach(_test IN LISTS _tests)
  get_test_property(${_test} TIMEOUT _timeout)
  if(NOT _timeout)
    set_tests_properties(${_test} PROPERTIES TIMEOUT 600)
  endif()
endforeach()
set_tests_properties(${_tests} PROPERTIES LABELS "sam3_segmentation;gpu")

# The SDK-free tests, which the hosted CI job also builds on their own.
add_subdirectory(host)
