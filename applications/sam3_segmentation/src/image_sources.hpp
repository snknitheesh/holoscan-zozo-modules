// SPDX-FileCopyrightText: Copyright (c) 2026 zozo
// SPDX-License-Identifier: Apache-2.0
//
// Image sources for the application: synthetic frames of a scene with known
// instances, and a list of JPEG or PPM files. Both emit a fixed
// number of frames on a clock, numbered from 1, then idle. A frame that a
// busy consumer pushes back is sent again on the next tick with its original
// capture time. Given the count of frames done downstream, they also hold
// each frame until the one before it is done. And a V4L2 webcam, for real
// time: connected with only the newest frame kept, it is never held back.

#pragma once

#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/sam3/pixel_math.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>

#include "image_files.hpp"

namespace sam3_app {

using holoscan::sam3::channels;
using holoscan::sam3::kMaxImageSide;
using holoscan::sam3::PixelFormat;

struct SyntheticImageSourceConfig {
  int width{1280};
  int height{720};
  std::uint32_t count{100};
  std::chrono::nanoseconds period{std::chrono::milliseconds{33}};
  PixelFormat format{PixelFormat::kRgb8};
  // Emit frames in GPU memory rather than host memory.
  bool device_output{true};
  // Emit frame 0 of the scene every time, as a still camera of a still scene.
  bool still{false};
  // When set, the count of frames done downstream: a frame goes out only
  // once it has reached the number of frames out, so one at a time.
  std::shared_ptr<const std::atomic<std::uint32_t>> done;
  // Real time: when set, the id of the last frame reported downstream. Once
  // every frame is out, the last goes again, about every 100 ms, until it is
  // reported: on drop-oldest edges, and in a segmenter that skips images
  // while its outputs are all held, a frame may be lost on the way, and the
  // run waits for the last.
  std::shared_ptr<const std::atomic<std::uint64_t>> reported;
};

// @throws std::invalid_argument naming the first unusable field.
void validate_config(const SyntheticImageSourceConfig& config);

// Frame f (1, 2, ...) is make_shape_scene(width, height, f - 1), or frame 0
// when still, drawn in `format`.
class SyntheticImageSourceOp final : public holoscan::Operator<> {
 public:
  // @throws std::invalid_argument if `config` is not valid.
  explicit SyntheticImageSourceOp(SyntheticImageSourceConfig config);

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  void start() override;
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;

  holoscan::Output<holoscan::schema::ImageT> image;

 private:
  SyntheticImageSourceConfig config_;
  std::vector<std::uint8_t> pixels_;
  std::uint32_t emitted_{};
  std::optional<holoscan::TimePoint> pending_capture_;
  // Ticks since every frame went out, for sending the last again.
  std::uint64_t idle_ticks_{};
};

struct ImageFileSourceConfig {
  std::vector<std::filesystem::path> files;
  // Frames to emit; 0 emits every file once.
  std::uint32_t count{0};
  // Start over after the last file until `count` frames are out.
  bool loop{false};
  std::chrono::nanoseconds period{std::chrono::milliseconds{33}};
  // Emit BGR8 rather than RGB8.
  bool bgr{false};
  // As for SyntheticImageSourceConfig.
  std::shared_ptr<const std::atomic<std::uint32_t>> done;
};

// @throws std::invalid_argument naming the first unusable field.
void validate_config(const ImageFileSourceConfig& config);

// Frame f (1, 2, ...) is files[(f - 1) % files.size()], decoded into GPU
// memory as RGB8 (or BGR8): JPEG files with nvJPEG, PPM files on the host.
class ImageFileSourceOp final : public holoscan::Operator<> {
 public:
  // Reads every file's header to size the output.
  // @throws std::invalid_argument if `config` is not valid, or
  // std::runtime_error for a file it cannot use.
  explicit ImageFileSourceOp(ImageFileSourceConfig config);
  ~ImageFileSourceOp() override;

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  void start() override;
  void stop() override;
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;

  // Frames this source emits in total.
  [[nodiscard]] std::uint32_t frame_count() const noexcept { return total_; }

  holoscan::Output<holoscan::schema::ImageT> image;

 private:
  ImageFileSourceConfig config_;
  std::vector<ImageFileInfo> infos_;
  std::uint64_t max_bytes_{};
  std::uint32_t total_{};
  std::uint32_t emitted_{};
  std::optional<holoscan::TimePoint> pending_capture_;
  std::unique_ptr<JpegDecoder> decoder_;
  // The last JPEG's bytes, which its decode may read until `jpeg_done_`, an
  // event recorded after it on its stream. The next JPEG waits for it before
  // reusing the bytes and the decoder: by then it is long done.
  std::vector<std::uint8_t> jpeg_bytes_;
  cudaEvent_t jpeg_done_{};
  bool jpeg_pending_{};

  void release_jpeg() noexcept;
};

struct CameraSourceConfig {
  std::filesystem::path device{"/dev/video0"};
  int width{640};
  int height{480};
  // Frames to emit; 0 runs until the application is stopped.
  std::uint32_t count{0};
  // Optional: counts the camera's frames that never went out: those the
  // driver dropped (gaps in its sequence numbers), those replaced by a newer
  // one before they were read, and those the graph had no room for.
  std::shared_ptr<std::atomic<std::uint64_t>> dropped;
  // With a count: when set, the id of the last frame reported downstream.
  // Frames go on until it reaches the count, as one may be lost on the way.
  std::shared_ptr<const std::atomic<std::uint64_t>> reported;
};

// Checks that `config.device` offers YUYV at the configured size.
// @throws std::invalid_argument naming what is wrong, with the YUYV sizes the
// device offers when the size is the problem.
void check_camera(const CameraSourceConfig& config);

// RGB8 frames in host memory from a V4L2 camera offering YUYV at the
// requested size, numbered from 1 and stamped with their capture time, with a
// header naming the camera frame "camera" and carrying the driver's sequence
// number. Only the camera's newest frame goes out. Connect it with drop-oldest edges
// (edges.hpp), so that a frame arriving while the segmenter is busy replaces
// the one waiting; on a blocking edge, a frame the segmenter has no room for
// is dropped here.
class CameraSourceOp final : public holoscan::Operator<> {
 public:
  // The device is opened in start() and closed in stop(), not here: the runtime may
  // construct an operator more than once, and a camera serves one owner at a time.
  explicit CameraSourceOp(CameraSourceConfig config);
  ~CameraSourceOp() override;

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  void start() override;
  void stop() override;
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;

  holoscan::Output<holoscan::schema::ImageT> image;

 private:
  struct Mapping {
    void* data{};
    std::size_t length{};
  };

  void unmap() noexcept;
  void release() noexcept;

  CameraSourceConfig config_;
  int fd_{-1};
  std::size_t pitch_{};
  std::vector<Mapping> buffers_;
  std::uint32_t emitted_{};
  // The driver's sequence number of the last frame read, if any.
  std::optional<std::uint32_t> last_sequence_;
  // Whether the point in the frame the driver stamps has been logged.
  bool logged_stamp_{};
};

}  // namespace sam3_app
