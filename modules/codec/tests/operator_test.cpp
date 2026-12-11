// SPDX-FileCopyrightText: Copyright (c) 2026 zozo
// SPDX-License-Identifier: Apache-2.0
//
// VideoEncoderOp and VideoDecoderOp through the SDK's operator test harness, on the backend `auto`
// picks: images of each encoding, in host and device memory, encoded with their headers and
// timestamps carried, keyframes at the GOP, and the raw stream written to a file; access units
// decoded back to RGB and NV12 images of the right size, in order and close to their sources; a
// change of size started as a new stream, or refused; empty and undecodable access units giving
// nothing; a stream with B-frames decoded in display order under each frame's own header; a
// stream's end handing out every frame the decoder holds; a capture time never made up; a backend
// that cannot run failing at startup; and unusable settings refused. Exits 77 (skipped) when no
// backend can encode and decode here, except in CI (ci_backend.hpp).

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <holoscan/codec/bitstream.hpp>
#include <holoscan/codec/test_video.hpp>
#include <holoscan/codec/video_codec.hpp>
#include <holoscan/codec/video_decoder_op.hpp>
#include <holoscan/codec/video_encoder_op.hpp>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/run_session.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/testing/compile_options.hpp>
#include <holoscan/testing/operator_test_harness.hpp>

#include "ci_backend.hpp"
#include "reordered_stream.hpp"
#include "test_support.hpp"

namespace holoscan::codec {
namespace {

using Bytes = std::vector<std::uint8_t>;
using ImageSnapshot = holoscan::testing::Snapshot<holoscan::schema::ImageT>;
using FrameSnapshot = holoscan::testing::Snapshot<schema::EncodedVideoFrameT>;

constexpr std::int64_t kFirstCapture = 1'000'000'000;
constexpr std::int64_t kFramePeriod = 33'333'333;

// A run's failure on one line: SDK 5.1 word-wraps the diagnostics it describes, so a message
// the tests look for may span lines.
std::string one_line(const std::string& text) {
  std::string line;
  bool space = false;
  for (const char c : text) {
    if (std::isspace(static_cast<unsigned char>(c)) != 0) {
      space = true;
      continue;
    }
    if (space && !line.empty()) line += ' ';
    space = false;
    line += c;
  }
  return line;
}

// A harness for `config` that compiles its graph strictly: a connection whose Tensor or schema
// field the SDK cannot prove fails, as SDK 5.3 makes the default.
template <typename Op, typename Config>
auto strict_test(const Config& config) {
  auto harness = holoscan::testing::create_operator_test<Op>(config);
  harness.set_compile_options(holoscan::testing::strict_compile_options());
  return harness;
}

// A host tensor owning `bytes`, with `shape` (packed).
std::shared_ptr<holoscan::Tensor> host_tensor(Bytes bytes, std::vector<std::int64_t> shape) {
  struct Storage {
    DLManagedTensor managed{};
    std::vector<std::int64_t> shape;
    Bytes bytes;
  };
  auto storage = std::make_unique<Storage>();
  storage->shape = std::move(shape);
  storage->bytes = std::move(bytes);
  storage->managed.dl_tensor = {.data = storage->bytes.data(),
                                .device = {kDLCPU, 0},
                                .ndim = static_cast<std::int32_t>(storage->shape.size()),
                                .dtype = {kDLUInt, 8, 1},
                                .shape = storage->shape.data(),
                                .strides = nullptr,
                                .byte_offset = 0};
  storage->managed.manager_ctx = storage.get();
  storage->managed.deleter = [](DLManagedTensor* value) {
    delete static_cast<Storage*>(value->manager_ctx);
  };
  return std::make_shared<holoscan::Tensor>(&storage.release()->managed);
}

holoscan::schema::ImageEncoding encoding_of(PixelFormat format) {
  switch (format) {
    case PixelFormat::kBgr8:
      return holoscan::schema::ImageEncoding_BGR8;
    case PixelFormat::kRgba8:
      return holoscan::schema::ImageEncoding_RGBA8;
    case PixelFormat::kBgra8:
      return holoscan::schema::ImageEncoding_BGRA8;
    case PixelFormat::kNv12:
      return holoscan::schema::ImageEncoding_NV12;
    case PixelFormat::kRgb8:
      break;
  }
  return holoscan::schema::ImageEncoding_RGB8;
}

// BT.709 limited-range NV12 of an RGB8 image, on the host, as a reference for NV12 input.
Bytes to_nv12(const Bytes& rgb, int width, int height) {
  const auto clamp = [](double v) {
    return static_cast<std::uint8_t>(std::clamp(v + 0.5, 0.0, 255.0));
  };
  const int cw = (width + 1) / 2;
  const int ch = (height + 1) / 2;
  Bytes nv12(static_cast<std::size_t>(width) * height + static_cast<std::size_t>(cw) * 2 * ch);
  const auto pixel = [&](int x, int y, int c) {
    x = std::min(x, width - 1);
    y = std::min(y, height - 1);
    return static_cast<double>(rgb[(static_cast<std::size_t>(y) * width + x) * 3 + c]);
  };
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const double l = 0.2126 * pixel(x, y, 0) + 0.7152 * pixel(x, y, 1) + 0.0722 * pixel(x, y, 2);
      nv12[static_cast<std::size_t>(y) * width + x] = clamp(16.0 + 219.0 / 255.0 * l);
    }
  }
  std::uint8_t* uv = nv12.data() + static_cast<std::size_t>(width) * height;
  for (int y = 0; y < ch; ++y) {
    for (int x = 0; x < cw; ++x) {
      double r = 0, g = 0, b = 0;
      for (int d = 0; d < 4; ++d) {
        r += pixel(2 * x + d % 2, 2 * y + d / 2, 0) / 4;
        g += pixel(2 * x + d % 2, 2 * y + d / 2, 1) / 4;
        b += pixel(2 * x + d % 2, 2 * y + d / 2, 2) / 4;
      }
      const double l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      uv[(static_cast<std::size_t>(y) * cw + x) * 2] =
          clamp(128.0 + 224.0 / 255.0 * (b - l) / 1.8556);
      uv[(static_cast<std::size_t>(y) * cw + x) * 2 + 1] =
          clamp(128.0 + 224.0 / 255.0 * (r - l) / 1.5748);
    }
  }
  return nv12;
}

// Frame `index` of the test video as an image of `format`, with a header whose capture time
// and frame id identify it.
holoscan::schema::ImageT test_image(int width, int height, std::uint32_t index,
                                    PixelFormat format = PixelFormat::kRgb8) {
  const Bytes rgb = render_test_frame(width, height, index);
  holoscan::schema::ImageT image;
  image.width = width;
  image.height = height;
  image.encoding = encoding_of(format);
  image.header = std::make_shared<holoscan::schema::HeaderT>();
  image.header->capture_timestamp_ns = kFirstCapture + kFramePeriod * index;
  image.header->frame_id = "camera_" + std::to_string(index);
  image.header->device_sequence = index + 1U;
  if (format == PixelFormat::kNv12) {
    Bytes nv12 = to_nv12(rgb, width, height);
    const std::uint64_t luma = static_cast<std::uint64_t>(width) * height;
    const auto chroma_row = static_cast<std::uint32_t>(2 * ((width + 1) / 2));
    image.plane_layouts = {
        holoscan::schema::ImagePlaneLayout(0, static_cast<std::uint32_t>(width), luma),
        holoscan::schema::ImagePlaneLayout(luma, chroma_row, nv12.size() - luma)};
    const auto size = static_cast<std::int64_t>(nv12.size());
    image.data = host_tensor(std::move(nv12), {size});
    return image;
  }
  const int channels = bytes_per_pixel(format);
  Bytes pixels(static_cast<std::size_t>(width) * height * channels);
  for (std::size_t p = 0; p < static_cast<std::size_t>(width) * height; ++p) {
    const bool bgr = format == PixelFormat::kBgr8 || format == PixelFormat::kBgra8;
    pixels[p * channels + 0] = rgb[p * 3 + (bgr ? 2 : 0)];
    pixels[p * channels + 1] = rgb[p * 3 + 1];
    pixels[p * channels + 2] = rgb[p * 3 + (bgr ? 0 : 2)];
    if (channels == 4) pixels[p * channels + 3] = 255;
  }
  image.data = host_tensor(std::move(pixels), {height, width, channels});
  return image;
}

Bytes bytes_of(const holoscan::testing::TensorSnapshot& tensor) {
  Bytes bytes(tensor.bytes().size());
  std::memcpy(bytes.data(), tensor.bytes().data(), bytes.size());
  return bytes;
}

// Runs an encoder over `images`; the encoded frames, or none when the run fails (and
// `expect_failure` says whether it should).
std::vector<FrameSnapshot> run_encoder(const VideoEncoderConfig& config,
                                       const std::vector<holoscan::schema::ImageT>& images,
                                       bool device_input = false, bool expect_failure = false) {
  auto h = strict_test<VideoEncoderOp>(config);
  for (const auto& image : images) {
    if (!device_input) {
      h.push("image", image);
      continue;
    }
    // The same image with its pixels in device memory on GPU 0.
    holoscan::schema::ImageT on_device = image;
    auto copy = image.data->copy_to(DLDevice{kDLCUDA, 0});
    VERIFY_MSG(copy.has_value(), "copy to the device: " + (copy ? "" : copy.error().message));
    VERIFY(cudaDeviceSynchronize() == cudaSuccess);
    if (!copy) return {};
    on_device.data = std::make_shared<holoscan::Tensor>(std::move(*copy));
    h.push("image", on_device);
  }
  if (device_input) h.input_source_device("image", holoscan::DeviceId{0});
  h.capture_snapshot<schema::EncodedVideoFrameT>("bitstream");
  const auto result = h.run();
  if (expect_failure) {
    VERIFY_MSG(!result.ok(), "the encoder run should have failed");
    return {};
  }
  VERIFY_MSG(result.ok(), result.describe_failure());
  if (!result.ok()) return {};
  return result.snapshots<schema::EncodedVideoFrameT>("bitstream");
}

// The encoded frames as decoder input.
std::vector<schema::EncodedVideoFrameT> as_input(const std::vector<FrameSnapshot>& frames) {
  std::vector<schema::EncodedVideoFrameT> inputs;
  for (const FrameSnapshot& frame : frames) {
    schema::EncodedVideoFrameT input = frame.metadata();
    Bytes bytes = bytes_of(frame.tensor(schema::EncodedVideoFrameTensorFields::data));
    const auto size = static_cast<std::int64_t>(bytes.size());
    input.data = host_tensor(std::move(bytes), {size});
    inputs.push_back(std::move(input));
  }
  return inputs;
}

std::vector<ImageSnapshot> run_decoder(const VideoDecoderConfig& config,
                                       const std::vector<schema::EncodedVideoFrameT>& frames) {
  auto h = strict_test<VideoDecoderOp>(config);
  for (const auto& frame : frames) h.push("bitstream", frame);
  h.output_device("image", holoscan::DeviceId{0});
  h.capture_snapshot<holoscan::schema::ImageT>("image");
  const auto result = h.run();
  VERIFY_MSG(result.ok(), result.describe_failure());
  if (!result.ok()) return {};
  return result.snapshots<holoscan::schema::ImageT>("image");
}

// The frames here are at most 800x600: smaller pools than the default 1920x1080, on a GPU other
// processes share.
constexpr int kMaxWidth = 800;
constexpr int kMaxHeight = 600;

VideoDecoderConfig decoder_config(PixelFormat format = PixelFormat::kRgb8) {
  return VideoDecoderConfig{.backend = Backend::kAuto,
                            .output_format = format,
                            .max_width = kMaxWidth,
                            .max_height = kMaxHeight};
}

VideoEncoderConfig encoder_config(Codec codec, std::uint32_t gop = 30) {
  VideoEncoderConfig config;
  config.max_width = kMaxWidth;
  config.max_height = kMaxHeight;
  config.settings.backend = Backend::kAuto;
  config.settings.codec = codec;
  config.settings.rate_control = RateControl::kConstQp;
  config.settings.qp = 22;
  config.settings.gop = gop;
  return config;
}

// RGB8 host images in, frames out with the images' headers, pts, keyframes at the GOP, and the
// raw stream in the file; decoded back to RGB8 and NV12 images close to their sources.
void check_round_trip(Codec codec) {
  constexpr std::uint32_t kFrames = 12;
  constexpr int kWidth = 640;
  constexpr int kHeight = 480;
  const auto file = std::filesystem::temp_directory_path() /
                    ("codec_operator_test." + std::string(codec_name(codec)));
  VideoEncoderConfig config = encoder_config(codec, 5);
  config.output_path = file;
  std::vector<holoscan::schema::ImageT> images;
  for (std::uint32_t i = 0; i < kFrames; ++i) images.push_back(test_image(kWidth, kHeight, i));
  const auto frames = run_encoder(config, images);
  VERIFY_MSG(frames.size() == kFrames, std::to_string(frames.size()) + " encoded frames");
  Bytes stream;
  for (std::uint32_t i = 0; i < frames.size(); ++i) {
    const schema::EncodedVideoFrameT meta = frames[i].metadata();
    const Bytes data = bytes_of(frames[i].tensor(schema::EncodedVideoFrameTensorFields::data));
    VERIFY(meta.codec ==
           (codec == Codec::kH264 ? schema::VideoCodec_H264 : schema::VideoCodec_H265));
    VERIFY(meta.width == kWidth && meta.height == kHeight);
    VERIFY(meta.frame_index == i);
    VERIFY(meta.pts == kFirstCapture + kFramePeriod * i);
    VERIFY(meta.keyframe == (i % 5 == 0));
    VERIFY(meta.keyframe == is_keyframe(codec, data));
    VERIFY(meta.header && meta.header->frame_id == "camera_" + std::to_string(i));
    VERIFY(meta.header && meta.header->device_sequence == i + 1U);
    stream.insert(stream.end(), data.begin(), data.end());
  }
  std::ifstream in(file, std::ios::binary);
  const Bytes written((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  VERIFY_MSG(written == stream, "the file holds " + std::to_string(written.size()) +
                                    " bytes, the frames " + std::to_string(stream.size()));
  std::filesystem::remove(file);

  for (const PixelFormat format : {PixelFormat::kRgb8, PixelFormat::kNv12, PixelFormat::kBgra8}) {
    const auto decoded = run_decoder(decoder_config(format), as_input(frames));
    VERIFY_MSG(decoded.size() == kFrames, std::string(pixel_format_name(format)) + ": " +
                                              std::to_string(decoded.size()) + " images");
    for (std::uint32_t i = 0; i < decoded.size(); ++i) {
      const holoscan::schema::ImageT meta = decoded[i].metadata();
      const holoscan::testing::TensorSnapshot& tensor =
          decoded[i].tensor(holoscan::schema::ImageTensorFields::data);
      VERIFY(meta.width == kWidth && meta.height == kHeight);
      VERIFY(meta.header && meta.header->capture_timestamp_ns == kFirstCapture + kFramePeriod * i);
      VERIFY(meta.header && meta.header->frame_id == "camera_" + std::to_string(i));
      VERIFY(tensor.source_device().device_type == kDLCUDA);
      const Bytes pixels = bytes_of(tensor);
      const Bytes source = render_test_frame(kWidth, kHeight, i);
      if (format == PixelFormat::kNv12) {
        VERIFY(meta.encoding == holoscan::schema::ImageEncoding_NV12);
        VERIFY(meta.plane_layouts.size() == 2);
        const Bytes expected = to_nv12(source, kWidth, kHeight);
        VERIFY(pixels.size() == expected.size());
        // Luma against the source's, as one-channel images.
        VERIFY(psnr(expected.data(), kWidth, pixels.data(), kWidth, kWidth, kHeight, 1) > 38.0);
      } else if (format == PixelFormat::kBgra8) {
        Bytes rgb(source.size());
        for (std::size_t p = 0; p < rgb.size() / 3; ++p) {
          rgb[p * 3] = pixels[p * 4 + 2];
          rgb[p * 3 + 1] = pixels[p * 4 + 1];
          rgb[p * 3 + 2] = pixels[p * 4];
          VERIFY(pixels[p * 4 + 3] == 255);
        }
        VERIFY(psnr(source, rgb, kWidth, kHeight, 3) > 35.0);
      } else {
        VERIFY(meta.encoding == holoscan::schema::ImageEncoding_RGB8);
        VERIFY(psnr(source, pixels, kWidth, kHeight, 3) > 35.0);
      }
    }
  }
}

// Each input encoding, in host or device memory, encodes to the same picture; an odd size is
// cropped back by the decoder.
void check_inputs(Codec codec) {
  struct Case {
    PixelFormat format;
    bool device;
    int width;
    int height;
  };
  const Case cases[] = {
      {PixelFormat::kBgr8, true, 640, 480},  {PixelFormat::kRgba8, false, 640, 480},
      {PixelFormat::kBgra8, true, 640, 480}, {PixelFormat::kNv12, false, 640, 480},
      {PixelFormat::kNv12, true, 640, 480},  {PixelFormat::kRgb8, true, 641, 361},
  };
  for (const Case& c : cases) {
    const std::string name = std::string(pixel_format_name(c.format)) +
                             (c.device ? " device " : " host ") + std::to_string(c.width) + "x" +
                             std::to_string(c.height);
    std::vector<holoscan::schema::ImageT> images;
    for (std::uint32_t i = 0; i < 3; ++i) {
      images.push_back(test_image(c.width, c.height, i, c.format));
    }
    const auto frames = run_encoder(encoder_config(codec), images, c.device);
    VERIFY_MSG(frames.size() == 3, name + ": " + std::to_string(frames.size()) + " frames");
    const auto decoded = run_decoder(decoder_config(), as_input(frames));
    VERIFY_MSG(decoded.size() == 3, name + ": " + std::to_string(decoded.size()) + " images");
    for (std::uint32_t i = 0; i < decoded.size(); ++i) {
      const holoscan::schema::ImageT meta = decoded[i].metadata();
      VERIFY(meta.width == c.width && meta.height == c.height);
      const Bytes pixels = bytes_of(decoded[i].tensor(holoscan::schema::ImageTensorFields::data));
      const double quality =
          psnr(render_test_frame(c.width, c.height, i), pixels, c.width, c.height, 3);
      VERIFY_MSG(quality > 34.0, name + ": PSNR " + std::to_string(quality));
    }
  }
}

// Access units in device memory decode as those in host memory do (the decoder copies them to
// the host).
void check_device_access_units(Codec codec) {
  std::vector<holoscan::schema::ImageT> images;
  for (std::uint32_t i = 0; i < 4; ++i) images.push_back(test_image(640, 480, i));
  auto inputs = as_input(run_encoder(encoder_config(codec), images));
  VERIFY(inputs.size() == 4);
  auto h = strict_test<VideoDecoderOp>(decoder_config());
  for (auto& input : inputs) {
    auto copy = input.data->copy_to(DLDevice{kDLCUDA, 0});
    VERIFY(cudaDeviceSynchronize() == cudaSuccess);
    if (!copy) return;
    input.data = std::make_shared<holoscan::Tensor>(std::move(*copy));
    h.push("bitstream", input);
  }
  h.input_source_device("bitstream", holoscan::DeviceId{0});
  h.output_device("image", holoscan::DeviceId{0});
  h.capture_snapshot<holoscan::schema::ImageT>("image");
  const auto result = h.run();
  VERIFY_MSG(result.ok(), result.describe_failure());
  if (!result.ok()) return;
  const auto decoded = result.snapshots<holoscan::schema::ImageT>("image");
  VERIFY_MSG(decoded.size() == 4, std::to_string(decoded.size()) + " images");
  for (std::uint32_t i = 0; i < decoded.size(); ++i) {
    const Bytes pixels = bytes_of(decoded[i].tensor(holoscan::schema::ImageTensorFields::data));
    const double quality = psnr(render_test_frame(640, 480, i), pixels, 640, 480, 3);
    VERIFY_MSG(quality > 34.0, "image " + std::to_string(i) + ": PSNR " + std::to_string(quality));
  }
}

// A change of size starts a new stream with a keyframe, which the decoder follows; refused when
// allow_resolution_change is off.
void check_size_change(Codec codec) {
  std::vector<holoscan::schema::ImageT> images;
  for (std::uint32_t i = 0; i < 4; ++i) images.push_back(test_image(640, 480, i));
  for (std::uint32_t i = 4; i < 8; ++i) images.push_back(test_image(800, 600, i));
  const auto frames = run_encoder(encoder_config(codec, 100), images);
  VERIFY(frames.size() == 8);
  for (std::uint32_t i = 0; i < frames.size(); ++i) {
    const auto meta = frames[i].metadata();
    VERIFY(meta.keyframe == (i == 0 || i == 4));
    VERIFY(meta.frame_index == i % 4);
    VERIFY(meta.width == (i < 4 ? 640 : 800));
  }
  const auto decoded = run_decoder(decoder_config(), as_input(frames));
  VERIFY_MSG(decoded.size() == 8, std::to_string(decoded.size()) + " images across the change");
  for (std::uint32_t i = 0; i < decoded.size(); ++i) {
    VERIFY(decoded[i].metadata().width == (i < 4 ? 640 : 800));
    VERIFY(decoded[i].metadata().header->capture_timestamp_ns == kFirstCapture + kFramePeriod * i);
  }
  VideoEncoderConfig strict = encoder_config(codec, 100);
  strict.allow_resolution_change = false;
  (void)run_encoder(strict, images, false, true);
}

// Empty access units and those before the first keyframe give no image.
void check_stream_edges(Codec codec) {
  std::vector<holoscan::schema::ImageT> images;
  for (std::uint32_t i = 0; i < 8; ++i) images.push_back(test_image(640, 480, i));
  auto inputs = as_input(run_encoder(encoder_config(codec, 4), images));
  VERIFY(inputs.size() == 8);
  if (inputs.size() != 8) return;
  // Join at frame 1: frames 1 to 3 cannot be decoded; an empty access unit in the middle.
  inputs.erase(inputs.begin());
  schema::EncodedVideoFrameT empty = inputs[4];
  empty.data = host_tensor({}, {0});
  inputs.insert(inputs.begin() + 4, empty);
  const auto decoded = run_decoder(decoder_config(), inputs);
  VERIFY_MSG(decoded.size() == 4, std::to_string(decoded.size()) + " images");
  for (std::uint32_t i = 0; i < decoded.size(); ++i) {
    VERIFY(decoded[i].metadata().header->capture_timestamp_ns ==
           kFirstCapture + kFramePeriod * (i + 4));
  }
}

// A stream with B-frames from another encoder, in decode order: with low latency off, every
// image comes out in display order with its own access unit's header, the last ones on the
// access unit that ends the stream.
std::vector<schema::EncodedVideoFrameT> reordered_inputs(Codec codec) {
  const auto units = test::load_reordered_stream(codec);
  std::vector<schema::EncodedVideoFrameT> inputs;
  for (std::size_t i = 0; i < units.size(); ++i) {
    const std::uint32_t index = units[i].display_index;
    schema::EncodedVideoFrameT input;
    input.header = std::make_shared<holoscan::schema::HeaderT>();
    input.header->capture_timestamp_ns = kFirstCapture + kFramePeriod * index;
    input.header->device_sequence = index + 1U;
    input.codec = codec == Codec::kH264 ? schema::VideoCodec_H264 : schema::VideoCodec_H265;
    input.width = test::kReorderedWidth;
    input.height = test::kReorderedHeight;
    input.pts = input.header->capture_timestamp_ns;
    input.keyframe = is_keyframe(codec, units[i].data);
    input.frame_index = i;
    input.end_of_stream = i + 1 == units.size();
    const auto size = static_cast<std::int64_t>(units[i].data.size());
    input.data = host_tensor(units[i].data, {size});
    inputs.push_back(std::move(input));
  }
  return inputs;
}

// Every image of the reordered stream came out once, in display order, with its own header.
void check_reordered_images(const std::vector<ImageSnapshot>& decoded) {
  VERIFY_MSG(decoded.size() == test::kReorderedFrames, std::to_string(decoded.size()) + " images");
  for (std::uint32_t i = 0; i < decoded.size(); ++i) {
    const holoscan::schema::ImageT meta = decoded[i].metadata();
    VERIFY_MSG(meta.header && meta.header->device_sequence == i + 1U,
               "image " + std::to_string(i) + " carries the header of frame " +
                   std::to_string(meta.header ? meta.header->device_sequence - 1U : 0U));
    VERIFY(meta.header && meta.header->capture_timestamp_ns == kFirstCapture + kFramePeriod * i);
    const double quality =
        psnr(render_test_frame(test::kReorderedWidth, test::kReorderedHeight, i),
             bytes_of(decoded[i].tensor(holoscan::schema::ImageTensorFields::data)),
             test::kReorderedWidth, test::kReorderedHeight, 3);
    VERIFY_MSG(quality > 34.0, "image " + std::to_string(i) + ": PSNR " + std::to_string(quality));
  }
}

void check_reordered(Codec codec) {
  VideoDecoderConfig config = decoder_config();
  config.low_latency = false;
  check_reordered_images(run_decoder(config, reordered_inputs(codec)));
}

// The same with every pts 0, as a producer that sets none sends: VideoDecoderOp warns that the
// access units waiting for their image share a pts. Where the decoder says which access unit each
// frame came from (NVDEC), each image still has its own header. Jetson Orin's does not, so there
// every image comes out, but which header it carries cannot be told.
void check_reordered_without_pts(Codec codec, bool exact) {
  auto inputs = reordered_inputs(codec);
  for (auto& input : inputs) input.pts = 0;
  VideoDecoderConfig config = decoder_config();
  config.low_latency = false;
  std::vector<ImageSnapshot> decoded;
  const std::string log = test::output_of([&] { decoded = run_decoder(config, inputs); });
  VERIFY_MSG(log.find("share the pts") != std::string::npos, "no warning about the shared pts");
  if (exact) {
    check_reordered_images(decoded);
  } else {
    VERIFY_MSG(decoded.size() == test::kReorderedFrames,
               std::to_string(decoded.size()) + " images");
  }
}

// A stream with B-frames with low latency on, which it does not support: Jetson Orin's decoder
// hands the images out in decode order, each with its own header, and VideoDecoderOp warns.
void check_reordered_low_latency(Codec codec) {
  const auto inputs = reordered_inputs(codec);
  std::vector<ImageSnapshot> decoded;
  const std::string log = test::output_of([&] { decoded = run_decoder(decoder_config(), inputs); });
  VERIFY_MSG(log.find("turn low_latency off") != std::string::npos,
             "no warning about images out of order");
  VERIFY_MSG(decoded.size() == inputs.size(), std::to_string(decoded.size()) + " images");
  for (std::size_t i = 0; i < decoded.size() && i < inputs.size(); ++i) {
    const holoscan::schema::ImageT meta = decoded[i].metadata();
    VERIFY_MSG(meta.header && meta.header->device_sequence == inputs[i].header->device_sequence,
               "image " + std::to_string(i) + " does not carry its access unit's header");
  }
}

// With room for 1 image per compute(), the frames the decoder hands out together (Jetson Orin's
// gives a stream's first frames one or two access units late) are copied, held, and emitted
// first by the next computes (the last ones by empty end-of-stream markers): none is lost and the
// order and headers hold. A stream without reordering, as low latency needs. NVDEC hands each
// frame out with its own access unit, so there nothing is held (`late_frames` false) and only the
// order and headers are checked; codec_fault_test holds images on every platform, with a fake
// decoder.
void check_held_images(Codec codec, bool late_frames) {
  constexpr std::uint32_t kFrames = 12;
  constexpr int kWidth = 640;
  constexpr int kHeight = 480;
  std::vector<holoscan::schema::ImageT> images;
  for (std::uint32_t i = 0; i < kFrames; ++i) images.push_back(test_image(kWidth, kHeight, i));
  auto inputs = as_input(run_encoder(encoder_config(codec, 100), images));
  VERIFY_MSG(inputs.size() == kFrames, std::to_string(inputs.size()) + " encoded frames");
  if (inputs.empty()) return;
  schema::EncodedVideoFrameT marker = inputs.back();
  marker.data = host_tensor({}, {0});
  marker.end_of_stream = true;
  for (int i = 0; i < 4; ++i) inputs.push_back(marker);
  VideoDecoderConfig config = decoder_config();
  config.max_images_per_compute = 1;
  std::vector<ImageSnapshot> decoded;
  const std::string log = test::output_of([&] { decoded = run_decoder(config, inputs); });
  VERIFY_MSG(
      !late_frames || log.find("copied and emitted first in the next ones") != std::string::npos,
      "no image was held");
  VERIFY_MSG(decoded.size() == kFrames, std::to_string(decoded.size()) + " images");
  for (std::uint32_t i = 0; i < decoded.size(); ++i) {
    const holoscan::schema::ImageT meta = decoded[i].metadata();
    VERIFY_MSG(meta.header && meta.header->device_sequence == i + 1U,
               "image " + std::to_string(i) + " carries the header of frame " +
                   std::to_string(meta.header ? meta.header->device_sequence - 1U : 0U));
    const double quality = psnr(
        render_test_frame(kWidth, kHeight, i),
        bytes_of(decoded[i].tensor(holoscan::schema::ImageTensorFields::data)), kWidth, kHeight, 3);
    VERIFY_MSG(quality > 35.0, "image " + std::to_string(i) + ": PSNR " + std::to_string(quality));
  }
}

// With frames_per_stream, the encoder marks each stream's last access unit end_of_stream and
// starts the next with a keyframe; a decoder without low latency hands out every frame it holds
// there. An empty access unit marked end_of_stream ends a stream too.
void check_end_of_stream(Codec codec) {
  std::vector<holoscan::schema::ImageT> images;
  for (std::uint32_t i = 0; i < 10; ++i) images.push_back(test_image(640, 480, i));
  VideoEncoderConfig config = encoder_config(codec, 100);
  config.settings.low_latency = false;
  config.frames_per_stream = 6;
  const auto frames = run_encoder(config, images);
  VERIFY(frames.size() == 10);
  for (std::uint32_t i = 0; i < frames.size(); ++i) {
    const auto meta = frames[i].metadata();
    VERIFY_MSG(meta.end_of_stream == (i == 5), "frame " + std::to_string(i) + " end_of_stream");
    VERIFY(meta.keyframe == (i == 0 || i == 6));
    VERIFY(meta.frame_index == (i < 6 ? i : i - 6));
  }
  auto inputs = as_input(frames);
  // The second stream ends with an empty access unit.
  schema::EncodedVideoFrameT end = inputs.back();
  end.data = host_tensor({}, {0});
  end.end_of_stream = true;
  inputs.push_back(end);
  VideoDecoderConfig decoder = decoder_config();
  decoder.low_latency = false;
  const auto decoded = run_decoder(decoder, inputs);
  VERIFY_MSG(decoded.size() == 10, std::to_string(decoded.size()) + " images");
  for (std::uint32_t i = 0; i < decoded.size(); ++i) {
    VERIFY(decoded[i].metadata().header->capture_timestamp_ns == kFirstCapture + kFramePeriod * i);
  }
}

// An image without a capture time keeps none through the codec: the decoded header is the
// encoded image's, not the pts the encoder made up from the frame's index.
void check_capture_time_kept(Codec codec) {
  std::vector<holoscan::schema::ImageT> images;
  for (std::uint32_t i = 0; i < 3; ++i) {
    images.push_back(test_image(640, 480, i));
    images.back().header->capture_timestamp_ns = 0;
  }
  const auto frames = run_encoder(encoder_config(codec), images);
  VERIFY(frames.size() == 3);
  const auto decoded = run_decoder(decoder_config(), as_input(frames));
  VERIFY(decoded.size() == 3);
  for (std::uint32_t i = 0; i < decoded.size(); ++i) {
    const auto meta = decoded[i].metadata();
    VERIFY(meta.header && meta.header->capture_timestamp_ns == 0);
    VERIFY(meta.header && meta.header->device_sequence == i + 1U);
  }
}

// `kFrames` RGB8 test frames in host memory, one per activation, frame n with device_sequence
// n + 1; one the encoder has no room for goes again on the next tick.
class ImageSourceOp final : public holoscan::Operator<> {
 public:
  static constexpr std::uint32_t kFrames = 12;
  static constexpr int kWidth = 320;
  static constexpr int kHeight = 240;

  void setup(holoscan::OperatorSpec& spec) override {
    spec.output(image, "image")
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation =
                holoscan::TensorRepresentation{
                    .memory_kind = holoscan::MemoryKind::kHost,
                    .dtype = DLDataType{kDLUInt, 8U, 1U},
                    .rank = 3U,
                    .strides = holoscan::TensorStridePolicy::kContiguousOnly,
                },
            .bounds = holoscan::tensor_bounds(std::uint64_t{kWidth} * kHeight * 3U),
            .storage = holoscan::TensorOutputStorage::kRuntimePool,
        })
        .produces_field(holoscan::schema::ImageFields::encoding,
                        {holoscan::schema::ImageEncoding_RGB8})
        .payload_options(holoscan::PayloadOptions{
            .schema = holoscan::schema_identity<holoscan::schema::ImageT>(),
        });
  }
  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = std::chrono::milliseconds{5}});
    return result;
  }
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& /*context*/) override {
    if (sent_ >= kFrames) return {};
    const auto pixels = render_test_frame(kWidth, kHeight, sent_);
    auto loan = image.allocate_tensor(
        holoscan::TensorLoanRequest{.shape = std::array<std::int64_t, 3>{kHeight, kWidth, 3},
                                    .dtype = DLDataType{kDLUInt, 8U, 1U}});
    if (!loan) return holoscan::make_unexpected(std::move(loan).error());
    auto written = loan->write_host_and_commit([&](const holoscan::TensorOutputWriteGuard& writer)
                                                   -> holoscan::expected<void, holoscan::Error> {
      std::memcpy(writer.data_as<std::uint8_t>(), pixels.data(), pixels.size());
      return {};
    });
    if (!written) return holoscan::make_unexpected(std::move(written).error());
    holoscan::schema::ImageT descriptor;
    descriptor.width = kWidth;
    descriptor.height = kHeight;
    descriptor.encoding = holoscan::schema::ImageEncoding_RGB8;
    descriptor.header = std::make_shared<holoscan::schema::HeaderT>();
    descriptor.header->device_sequence = sent_ + 1U;
    descriptor.header->capture_timestamp_ns = kFirstCapture + kFramePeriod * sent_;
    if (auto sent = image.emit_tensor(std::move(*loan), descriptor); !sent) {
      return sent.error().code == holoscan::ErrorCode::kBackpressured
                 ? holoscan::expected<void, holoscan::Error>{}
                 : sent;
    }
    ++sent_;
    return {};
  }
  holoscan::Output<holoscan::schema::ImageT> image;

 private:
  std::uint32_t sent_{};
};

// Counts the access units it receives and completes the run after `expected`.
class UnitCountOp final : public holoscan::Operator<> {
 public:
  UnitCountOp(std::shared_ptr<std::atomic<std::uint32_t>> count, std::uint32_t expected)
      : count_(std::move(count)), expected_(expected) {}
  void setup(holoscan::OperatorSpec& spec) override { spec.input(bitstream, "bitstream"); }
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    auto unit = bitstream.receive();
    if (!unit) return holoscan::make_unexpected(std::move(unit).error());
    if (count_->fetch_add(1U) + 1U == expected_) context.request_completion();
    return {};
  }
  holoscan::Input<schema::EncodedVideoFrameT> bitstream;

 private:
  std::shared_ptr<std::atomic<std::uint32_t>> count_;
  std::uint32_t expected_;
};

// A decoder without low latency feeding an encoder over a default connection: the stream's end
// hands out the frames it held in one compute(), and the encoder's input has room for all of
// them, as the SDK sizes it from the decoder's declared burst rather than a depth pinned in
// setup().
void check_decoder_feeds_encoder(Codec codec) {
  holoscan::Graph graph{"transcode"};
  auto source = graph.op<ImageSourceOp>("source");
  VideoEncoderConfig first = encoder_config(codec, 100);
  first.settings.low_latency = false;
  first.frames_per_stream = 6;
  auto encoder = graph.op<VideoEncoderOp>("encoder", first);
  VideoDecoderConfig decoding = decoder_config();
  decoding.low_latency = false;
  auto decoder = graph.op<VideoDecoderOp>("decoder", decoding);
  auto reencoder = graph.op<VideoEncoderOp>("reencoder", encoder_config(codec));
  auto count = std::make_shared<std::atomic<std::uint32_t>>(0U);
  auto sink = graph.op<UnitCountOp>("sink", count, ImageSourceOp::kFrames);
  graph.add_flow(source->image, encoder->image);
  graph.add_flow(encoder->bitstream, decoder->bitstream);
  graph.add_flow(decoder->image, reencoder->image);
  // The re-encoder runs once per image of the burst, back to back: its own consumer needs room
  // for the whole burst too (the SDK sizes only the decoder's edge from it).
  graph.add_flow(reencoder->bitstream, sink->bitstream,
                 holoscan::ConnectionOptions{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                             .queue_depth = 18U});
  graph.partition("transcode").include_all();
  holoscan::CompileOptions options = holoscan::testing::strict_compile_options();
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "decoder", .output_port = "image", .device = holoscan::DeviceId{0}});
  const auto plan = holoscan::compile(graph, std::move(options));
  VERIFY_MSG(plan.ok(), one_line(holoscan::format_diagnostics(plan.diagnostics(), plan.graph())));
  if (!plan.ok()) return;
  auto session = holoscan::run_async(plan);
  if (!session.wait_for(std::chrono::seconds{60})) {
    session.request_stop();
    session.wait();
    VERIFY_MSG(false, "the transcode did not finish within 60 s");
  }
  VERIFY_MSG(session.termination() == holoscan::RunTermination::kRequestedCompleted,
             one_line(holoscan::format_diagnostics(session.diagnostics(), plan.graph())));
  VERIFY_MSG(count->load() == ImageSourceOp::kFrames,
             std::to_string(count->load()) + " access units re-encoded");
}

// Counts the images it receives and completes the run after `expected`.
class ImageCountOp final : public holoscan::Operator<> {
 public:
  ImageCountOp(std::shared_ptr<std::atomic<std::uint32_t>> count, std::uint32_t expected)
      : count_(std::move(count)), expected_(expected) {}
  void setup(holoscan::OperatorSpec& spec) override { spec.input(image, "image"); }
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    auto received = image.receive();
    if (!received) return holoscan::make_unexpected(std::move(received).error());
    if (count_->fetch_add(1U) + 1U == expected_) context.request_completion();
    return {};
  }
  holoscan::Input<holoscan::schema::ImageT> image;

 private:
  std::shared_ptr<std::atomic<std::uint32_t>> count_;
  std::uint32_t expected_;
};

// A decoder whose output queue has room for 2 images, when a stream's end hands out 6: the
// emits it refuses for want of room are held and emitted by the next compute()s, instead of
// failing the run.
void check_output_full(Codec codec) {
  constexpr std::uint32_t kStream = 6;
  holoscan::Graph graph{"full"};
  auto source = graph.op<ImageSourceOp>("source");
  VideoEncoderConfig encoding = encoder_config(codec, 100);
  encoding.settings.low_latency = false;
  encoding.frames_per_stream = kStream;
  auto encoder = graph.op<VideoEncoderOp>("encoder", encoding);
  VideoDecoderConfig decoding = decoder_config();
  decoding.low_latency = false;
  auto decoder = graph.op<VideoDecoderOp>("decoder", decoding);
  auto count = std::make_shared<std::atomic<std::uint32_t>>(0U);
  auto sink = graph.op<ImageCountOp>("sink", count, kStream);
  graph.add_flow(source->image, encoder->image);
  graph.add_flow(encoder->bitstream, decoder->bitstream);
  graph.add_flow(decoder->image, sink->image,
                 holoscan::ConnectionOptions{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                             .queue_depth = 2U});
  graph.partition("full").include_all();
  holoscan::CompileOptions options = holoscan::testing::strict_compile_options();
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "decoder", .output_port = "image", .device = holoscan::DeviceId{0}});
  const auto plan = holoscan::compile(graph, std::move(options));
  VERIFY_MSG(plan.ok(), one_line(holoscan::format_diagnostics(plan.diagnostics(), plan.graph())));
  if (!plan.ok()) return;
  auto session = holoscan::run_async(plan);
  if (!session.wait_for(std::chrono::seconds{60})) {
    session.request_stop();
    session.wait();
    VERIFY_MSG(false, "the run did not finish within 60 s");
  }
  VERIFY_MSG(session.termination() == holoscan::RunTermination::kRequestedCompleted,
             one_line(holoscan::format_diagnostics(session.diagnostics(), plan.graph())));
  VERIFY_MSG(count->load() == kStream, std::to_string(count->load()) + " images received");
}

// The run fails with `what` in its diagnostics.
void fails_with(const holoscan::testing::TestResult& result, const std::string& what) {
  const std::string failure = result.ok() ? "" : one_line(result.describe_failure());
  VERIFY_MSG(failure.find(what) != std::string::npos,
             "expected a failure with \"" + what + "\", got: " + failure);
}

// Images the encoder cannot read, and an access unit of no codec the decoder knows, fail the
// run with why. (The harness refuses other element types and non-contiguous tensors itself; the
// fault tests check the encoder's reader on those.)
void check_rejected_inputs() {
  const auto encoding = [](const holoscan::schema::ImageT& image) {
    auto h = strict_test<VideoEncoderOp>(encoder_config(Codec::kH264));
    h.push("image", image);
    h.capture_snapshot<schema::EncodedVideoFrameT>("bitstream");
    return h.run();
  };
  holoscan::schema::ImageT image = test_image(640, 480, 0);
  image.encoding = holoscan::schema::ImageEncoding_MONO8;
  fails_with(encoding(image), "unsupported image encoding");
  image = test_image(640, 480, 0);
  image.data = host_tensor(Bytes(640U * 480U * 3U), {480 * 640 * 3});
  fails_with(encoding(image), "shape must be");
  image.data = host_tensor(Bytes(640U * 480U * 4U), {480, 640, 4});
  fails_with(encoding(image), "shape must be");

  std::vector<holoscan::schema::ImageT> images{test_image(640, 480, 0)};
  auto inputs = as_input(run_encoder(encoder_config(Codec::kH264), images));
  VERIFY(inputs.size() == 1);
  if (inputs.empty()) return;
  inputs.front().codec = static_cast<schema::VideoCodec>(7);
  auto decoding = strict_test<VideoDecoderOp>(decoder_config());
  decoding.push("bitstream", inputs.front());
  decoding.output_device("image", holoscan::DeviceId{0});
  decoding.capture_snapshot<holoscan::schema::ImageT>("image");
  fails_with(decoding.run(), "unknown codec 7");
}

// A backend that cannot run here fails the run at startup, even when no frame ever comes.
void check_startup_failure() {
  std::optional<Backend> missing;
  for (const BackendStatus& status : probe_encoder_backends(Codec::kH264)) {
    if (!status.available) missing = status.backend;
  }
  if (!missing) return;  // Every backend works here.
  // Fails in start(), before the frame is computed.
  const auto fails_at_start = [](const auto& result) {
    const std::string failure = result.ok() ? "" : one_line(result.describe_failure());
    VERIFY_MSG(failure.find("stage=kStart") != std::string::npos,
               "expected a failure at startup, got: " + failure);
  };
  VideoEncoderConfig encoder = encoder_config(Codec::kH264);
  encoder.settings.backend = *missing;
  auto encoding = strict_test<VideoEncoderOp>(encoder);
  encoding.push("image", test_image(640, 480, 0));
  encoding.capture_snapshot<schema::EncodedVideoFrameT>("bitstream");
  fails_at_start(encoding.run());
  VideoDecoderConfig decoder = decoder_config();
  decoder.backend = *missing;
  std::vector<holoscan::schema::ImageT> images{test_image(640, 480, 0)};
  const auto inputs = as_input(run_encoder(encoder_config(Codec::kH264), images));
  VERIFY(inputs.size() == 1);
  if (inputs.empty()) return;
  auto decoding = strict_test<VideoDecoderOp>(decoder);
  decoding.push("bitstream", inputs.front());
  decoding.output_device("image", holoscan::DeviceId{0});
  decoding.capture_snapshot<holoscan::schema::ImageT>("image");
  fails_at_start(decoding.run());
}

void check_configs() {
  const auto encoder_rejects = [](VideoEncoderConfig config) {
    return test::throws<std::invalid_argument>([&] { VideoEncoderOp op(config); });
  };
  VideoEncoderConfig config;
  config.max_width = 100;
  VERIFY(encoder_rejects(config));
  config = {};
  config.settings.gop = 0;
  VERIFY(encoder_rejects(config));
  VideoDecoderConfig decoder;
  decoder.max_height = kMaxFrameSide + 1;
  VERIFY(test::throws<std::invalid_argument>([&] { VideoDecoderOp op(decoder); }));
  // Without low latency, room for less than a stream's end hands out.
  decoder = {};
  decoder.low_latency = false;
  decoder.max_images_per_compute = 16;
  VERIFY(test::throws<std::invalid_argument>([&] { VideoDecoderOp op(decoder); }));
  decoder.max_images_per_compute = 17;
  VideoDecoderOp accepted(decoder);
}

// Whether the decoder auto picks says which access unit each frame came from: NVDEC does,
// Jetson Orin's does not.
bool names_units(Codec codec) {
  return VideoDecoder(codec, Backend::kAuto, false).backend() == Backend::kNvcodec;
}

bool usable(Codec codec) {
  const auto any = [](const std::vector<BackendStatus>& statuses) {
    return std::any_of(statuses.begin(), statuses.end(),
                       [](const BackendStatus& s) { return s.available; });
  };
  return any(probe_encoder_backends(codec)) && any(probe_decoder_backends(codec));
}

}  // namespace
}  // namespace holoscan::codec

int main() {
  using namespace holoscan::codec;  // NOLINT(build/namespaces)
  std::vector<test::TestCase> cases{{"configs", check_configs}};
  for (const Codec codec : {Codec::kH264, Codec::kH265}) {
    if (!usable(codec)) {
      std::cout << codec_name(codec) << ": no backend encodes and decodes it here\n";
      continue;
    }
    const std::string name(codec_name(codec));
    cases.push_back({name + ": round trip, headers, file", [=] { check_round_trip(codec); }});
    cases.push_back({name + ": input encodings and memory", [=] { check_inputs(codec); }});
    cases.push_back(
        {name + ": access units in device memory", [=] { check_device_access_units(codec); }});
    cases.push_back({name + ": size change", [=] { check_size_change(codec); }});
    cases.push_back({name + ": empty and undecodable", [=] { check_stream_edges(codec); }});
    cases.push_back(
        {name + ": B-frames, display order, own headers", [=] { check_reordered(codec); }});
    if (names_units(codec)) {
      cases.push_back({name + ": B-frames without pts, own headers",
                       [=] { check_reordered_without_pts(codec, true); }});
    } else {
      cases.push_back({name + ": B-frames without pts, a warning",
                       [=] { check_reordered_without_pts(codec, false); }});
      cases.push_back({name + ": B-frames with low latency, a warning",
                       [=] { check_reordered_low_latency(codec); }});
    }
    cases.push_back({name + ": end of stream", [=] { check_end_of_stream(codec); }});
    cases.push_back({name + ": images beyond one compute's room held",
                     [=] { check_held_images(codec, !names_units(codec)); }});
    cases.push_back({name + ": no capture time made up", [=] { check_capture_time_kept(codec); }});
    cases.push_back({name + ": a decoder's burst fits a default edge",
                     [=] { check_decoder_feeds_encoder(codec); }});
    cases.push_back(
        {name + ": an output without room holds images", [=] { check_output_full(codec); }});
  }
  if (const auto required = test::ci_backend()) {
    // In CI the lane's backend must work, and be what auto picks.
    if (const std::string problem = test::backend_problem(*required); !problem.empty()) {
      std::cout << "FAIL: HOLOSCAN_CI_PLATFORM is set, but " << problem << '\n';
      return 1;
    }
    EncoderSettings automatic;
    automatic.backend = Backend::kAuto;
    const Backend picked = VideoEncoder(automatic).backend();
    if (picked != *required) {
      std::cout << "FAIL: auto picks " << backend_name(picked) << ", not "
                << backend_name(*required) << '\n';
      return 1;
    }
  }
  if (cases.size() == 1) {
    std::cout << "SKIPPED: no backend encodes and decodes here\n";
    return test::kSkipped;
  }
  if (usable(Codec::kH264)) cases.push_back({"rejected inputs", check_rejected_inputs});
  cases.push_back({"a backend that cannot run fails at startup", check_startup_failure});
  return test::run(cases);
}
