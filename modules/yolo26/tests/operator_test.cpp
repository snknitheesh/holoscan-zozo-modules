// SPDX-FileCopyrightText: Copyright (c) 2026 zozo
// SPDX-License-Identifier: Apache-2.0
//
// Yolo26DetectionOp on its own, through the SDK's operator test harness, with
// the stub model, so through TensorRT without downloaded weights: synthetic
// frames in every encoding, from GPU, host and pinned host memory, wide and
// tall, checked against their known detections; channels mislabeled, which
// swaps the classes; the score threshold and the capacity; an image size
// that changes; the capture time and frame id on every output; and images,
// settings and models it must reject. And, when it is built,
// Yolo26OverlayOp: its boxes layer and its labels.
//
// Usage: yolo26_operator_test DIR (a folder for the stub models and engines)

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/memory/tensor_storage.hpp>
#include <holoscan/memory/unbounded_allocator.hpp>
#include <holoscan/testing/operator_test_harness.hpp>
#include <holoscan/yolo26/letterbox.hpp>
#include <holoscan/yolo26/stub_model.hpp>
#include <holoscan/yolo26/synthetic_scene.hpp>
#include <holoscan/yolo26/yolo26_detection_op.hpp>

#include "operator_support.hpp"
#include "test_support.hpp"
#if HOLOSCAN_YOLO26_WITH_OVERLAY
#include <holoscan/visualization/holoviz_op.hpp>
#include <holoscan/yolo26/yolo26_overlay_op.hpp>
#endif

namespace holoscan::yolo26 {
namespace {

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

using holoscan::schema::ImageEncoding;
using holoscan::testing::TensorSnapshot;
using test::capture_time;
using test::check_truth;
using test::Frame;
using test::frames_of;
using test::image_tensor;
using test::Memory;
using test::scene_image;
using test::stage_on_gpu;
using test::values;

std::filesystem::path g_directory;

constexpr int kCapacity = 20;
const char* const kOutputs[] = {"boxes", "scores", "class_ids", "count"};

Yolo26DetectionConfig stub_config(int input_size = 640) {
  return Yolo26DetectionConfig{.model = write_stub_model(g_directory, input_size),
                               .input_size = input_size,
                               .max_detections = kCapacity,
                               .num_classes = kStubClasses};
}

void declare_outputs(holoscan::testing::OperatorTestHarness<Yolo26DetectionOp>& h) {
  for (const char* name : kOutputs) {
    h.output_device(name, holoscan::DeviceId{0});
    h.capture_snapshot<holoscan::Tensor>(name);
  }
}

// Frames 0..2 of a width x height scene in `format` from `memory`.
void check_detections(PixelFormat format, Memory memory, int width, int height, int input_size) {
  auto h = holoscan::testing::create_operator_test<Yolo26DetectionOp>(stub_config(input_size));
  for (std::uint32_t f = 0; f < 3; ++f) {
    holoscan::testing::TestSample<holoscan::schema::ImageT> sample{
        .data = scene_image(make_scene(width, height, f * 7U), format, memory),
        .capture_coordinate = capture_time(f)};
    sample.metadata.frame_id = 1U + f;
    h.push_samples<holoscan::schema::ImageT>("image", {std::move(sample)});
  }
  if (memory == Memory::kDevice) {
    stage_on_gpu(h, static_cast<std::uint64_t>(width) * height * channels(format));
  }
  declare_outputs(h);
  const auto result = h.run();
  VERIFY_MSG(result.ok(), result.describe_failure());
  if (!result.ok()) return;
  const auto frames = frames_of(result, kCapacity);
  VERIFY(frames.size() == 3);
  for (std::uint32_t f = 0; f < frames.size(); ++f) {
    check_truth(frames[f], make_scene(width, height, f * 7U), input_size);
    VERIFY(frames[f].metadata.capture_timestamp_ns == capture_time(f).count());
    VERIFY(frames[f].metadata.frame_id == 1U + f);
  }
}

// BGR pixels labeled RGB8 put the blue rectangle in the red plane: the stub
// then finds class 0 where the blue one is, and class 1 where the red one is.
void check_mislabeled_channels() {
  auto h = holoscan::testing::create_operator_test<Yolo26DetectionOp>(stub_config());
  const SyntheticScene scene = make_scene(1280, 720, 3);
  h.push("image", scene_image(scene, PixelFormat::kBgr8, Memory::kHost,
                              holoscan::schema::ImageEncoding_RGB8));
  declare_outputs(h);
  const auto result = h.run();
  VERIFY_MSG(result.ok(), result.describe_failure());
  if (!result.ok()) return;
  const auto frames = frames_of(result, kCapacity);
  VERIFY(frames.size() == 1);
  if (frames.size() != 1) return;
  std::vector<BoxDetection> swapped = scene_truth(scene);
  std::swap(swapped[0].class_id, swapped[1].class_id);
  std::swap(swapped[0].score, swapped[1].score);
  const TruthMatch match = match_truth(frames[0].detections, swapped, 5.0F, 1e-6F);
  VERIFY_MSG(match.missed == 0 && match.extra == 0, "the classes did not swap");
}

// Only the detections at or above the threshold, at most the capacity, best
// first.
void check_threshold_and_capacity() {
  const SyntheticScene scene = make_scene(1280, 720, 0);
  struct Case {
    float threshold;
    int capacity;
    std::vector<std::int32_t> classes;  // Of the first detections.
    int count;
  };
  for (const Case& c : {Case{0.85F, 5, {0}, 1}, Case{0.95F, 5, {}, 0}, Case{0.25F, 1, {0}, 1},
                        Case{0.0F, kStubRows, {0, 1}, kStubRows}}) {
    Yolo26DetectionConfig config = stub_config();
    config.score_threshold = c.threshold;
    config.max_detections = c.capacity;
    auto h = holoscan::testing::create_operator_test<Yolo26DetectionOp>(config);
    h.push("image", scene_image(scene, PixelFormat::kRgb8));
    declare_outputs(h);
    const auto result = h.run();
    VERIFY_MSG(result.ok(), result.describe_failure());
    if (!result.ok()) continue;
    const auto frames = frames_of(result, c.capacity);
    VERIFY(frames.size() == 1);
    if (frames.size() != 1) continue;
    const auto& d = frames[0].detections;
    VERIFY_MSG(static_cast<int>(d.size()) == c.count, "threshold " + std::to_string(c.threshold) +
                                                          ": " + std::to_string(d.size()) +
                                                          " detections");
    for (std::size_t i = 0; i < c.classes.size() && i < d.size(); ++i) {
      VERIFY(d[i].class_id == c.classes[i] && d[i].score == kStubScores[c.classes[i]]);
    }
    for (std::size_t i = 1; i < d.size(); ++i) {
      VERIFY(d[i].score <= d[i - 1].score);
      VERIFY(d[i].score >= c.threshold);
    }
  }
}

// The letterbox follows each image's size.
void check_size_change() {
  auto h = holoscan::testing::create_operator_test<Yolo26DetectionOp>(stub_config());
  const std::vector<SyntheticScene> scenes{make_scene(1280, 720, 1), make_scene(333, 500, 2),
                                           make_scene(1280, 720, 3), make_scene(64, 48, 4)};
  for (const SyntheticScene& scene : scenes) {
    h.push("image", scene_image(scene, PixelFormat::kRgba8, Memory::kDevice));
  }
  stage_on_gpu(h, 1280ULL * 720ULL * 4ULL);
  declare_outputs(h);
  const auto result = h.run();
  VERIFY_MSG(result.ok(), result.describe_failure());
  if (!result.ok()) return;
  const auto frames = frames_of(result, kCapacity);
  VERIFY(frames.size() == scenes.size());
  for (std::size_t i = 0; i < frames.size() && i < scenes.size(); ++i) {
    check_truth(frames[i], scenes[i], 640);
  }
}

// A run with `image` fails, saying `message`.
void check_run_fails(Yolo26DetectionConfig config, holoscan::schema::ImageT image,
                     const std::string& message) {
  auto h = holoscan::testing::create_operator_test<Yolo26DetectionOp>(std::move(config));
  h.push("image", std::move(image));
  declare_outputs(h);
  const auto result = h.run();
  VERIFY_MSG(!result.ok(), "expected a failure: " + message);
  VERIFY_MSG(one_line(result.describe_failure()).find(message) != std::string::npos,
             "expected '" + message + "' in: " + result.describe_failure());
}

void check_rejects_images() {
  const SyntheticScene scene = make_scene(320, 240, 0);
  holoscan::schema::ImageT mono = scene_image(scene, PixelFormat::kRgb8);
  mono.encoding = holoscan::schema::ImageEncoding_MONO8;
  check_run_fails(stub_config(), mono, "unsupported image encoding MONO8");
  // RGBA pixels labeled RGB8: four channels where three belong.
  check_run_fails(
      stub_config(),
      scene_image(scene, PixelFormat::kRgba8, Memory::kHost, holoscan::schema::ImageEncoding_RGB8),
      "uint8 [height, width, channels]");
}

void check_rejects_models() {
  const SyntheticScene scene = make_scene(320, 240, 0);
  // A model exported for another input size.
  Yolo26DetectionConfig other_size = stub_config(640);
  other_size.model = write_stub_model(g_directory, 320);
  check_run_fails(other_size, scene_image(scene, PixelFormat::kRgb8),
                  "export it for this input size");
  Yolo26DetectionConfig missing = stub_config();
  missing.model = g_directory / "no_such_model.onnx";
  check_run_fails(missing, scene_image(scene, PixelFormat::kRgb8), "cannot load");
}

void check_rejects_settings() {
  const auto rejects = [](auto edit) {
    Yolo26DetectionConfig config{.model = "model.onnx"};
    edit(config);
    return test::throws<std::invalid_argument>([&] { Yolo26DetectionOp op(config); });
  };
  VERIFY(rejects([](auto& c) { c.model.clear(); }));
  VERIFY(rejects([](auto& c) { c.input_size = 100; }));
  VERIFY(rejects([](auto& c) { c.input_size = 0; }));
  VERIFY(rejects([](auto& c) { c.input_size = 4128; }));
  VERIFY(rejects([](auto& c) { c.score_threshold = -0.1F; }));
  VERIFY(rejects([](auto& c) { c.score_threshold = 1.5F; }));
  VERIFY(rejects([](auto& c) { c.score_threshold = std::numeric_limits<float>::quiet_NaN(); }));
  VERIFY(rejects([](auto& c) { c.max_detections = 0; }));
  VERIFY(rejects([](auto& c) { c.num_classes = 0; }));
  VERIFY(rejects([](auto& c) { c.build_workspace_bytes = 1024; }));
  VERIFY(!rejects([](auto&) {}));
}

// The same frames with and without CUDA graphs: HoloInfer's replay of the
// inference changes no output byte.
void check_cuda_graphs_change_nothing() {
  const auto outputs = [](bool cuda_graphs) {
    Yolo26DetectionConfig config = stub_config();
    config.cuda_graphs = cuda_graphs;
    prepare_engine(config);
    auto h = holoscan::testing::create_operator_test<Yolo26DetectionOp>(config);
    for (std::uint32_t f = 0; f < 3; ++f) {
      h.push("image", scene_image(make_scene(1280, 720, f * 9U), PixelFormat::kRgb8));
    }
    declare_outputs(h);
    const auto result = h.run();
    VERIFY_MSG(result.ok(), result.describe_failure());
    std::vector<std::vector<std::byte>> bytes;
    for (const char* name : kOutputs) {
      for (const auto& snapshot : result.snapshots<holoscan::Tensor>(name)) {
        bytes.push_back(snapshot.bytes());
      }
    }
    return bytes;
  };
  const auto with_graphs = outputs(true);
  VERIFY(with_graphs.size() == 3U * std::size(kOutputs));
  VERIFY(with_graphs == outputs(false));
}

#if HOLOSCAN_YOLO26_WITH_OVERLAY
// `values` as a host tensor of `shape` and `dtype`.
template <typename T>
holoscan::Tensor host_tensor(const std::vector<T>& values, std::vector<std::int64_t> shape,
                             DLDataType dtype) {
  std::vector<std::uint8_t> bytes(values.size() * sizeof(T));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return *image_tensor(std::move(bytes), std::move(shape), Memory::kHost, dtype);
}

constexpr std::chrono::nanoseconds kOverlayCaptured = std::chrono::milliseconds(1234);
namespace viz = holoscan::visualization;
constexpr std::size_t kOverlayRowBytes = viz::kTextRunHeaderBytes + kOverlayLabelBytes;

struct OverlayOutput {
  holoscan::testing::SchemaSnapshot<holoscan::schema::ImageT> overlay;
  TensorSnapshot labels;
};

// The first `n` of three detections, in a 200x100 image, through the
// overlay; its two layers, or nothing if it failed.
std::optional<OverlayOutput> run_overlay(const std::vector<float>& boxes,
                                         const std::vector<float>& scores,
                                         const std::vector<std::int32_t>& class_ids,
                                         std::int32_t n) {
  auto h = holoscan::testing::create_operator_test<Yolo26OverlayOp>(
      Yolo26OverlayConfig{.width = 200, .height = 100, .max_detections = 3, .labels = {"person"}});
  namespace ht = holoscan::testing;
  h.push_frame(ht::frame_at(
      kOverlayCaptured, ht::input("boxes", host_tensor(boxes, {3, 4}, {kDLFloat, 32, 1})),
      ht::input("scores", host_tensor(scores, {3}, {kDLFloat, 32, 1})),
      ht::input("class_ids", host_tensor(class_ids, {3}, {kDLInt, 32, 1})),
      ht::input("count", host_tensor(std::vector<std::int32_t>{n}, {1}, {kDLInt, 32, 1}))));
  h.capture_snapshot<holoscan::schema::ImageT>("overlay");
  h.capture_snapshot<holoscan::Tensor>("labels");
  const auto result = h.run();
  VERIFY_MSG(result.ok(), result.describe_failure());
  if (!result.ok()) return std::nullopt;
  return OverlayOutput{result.snapshot<holoscan::schema::ImageT>("overlay"),
                       result.snapshot<holoscan::Tensor>("labels")};
}

// The RGBA pixel at (x, y) of a 200x100 overlay.
std::array<std::uint8_t, 4> pixel(const TensorSnapshot& image, int x, int y) {
  const auto* p = reinterpret_cast<const std::uint8_t*>(image.bytes().data()) + (y * 200 + x) * 4;
  return {p[0], p[1], p[2], p[3]};
}

// Row `row` of the labels: its header and its text.
std::pair<viz::TextRunHeader, std::string> label_row(const TensorSnapshot& labels,
                                                     std::size_t row) {
  const auto* p = reinterpret_cast<const char*>(labels.bytes().data()) + row * kOverlayRowBytes;
  viz::TextRunHeader header;
  std::memcpy(&header, p, sizeof(header));
  std::string text(p + viz::kTextRunHeaderBytes, kOverlayLabelBytes);
  text.erase(std::min(text.find('\0'), text.size()));
  return {header, text};
}

// Two detections: a box per detection, 2 px wide in its class's color, and a
// shadowed label above each, named when the class has a name.
void check_overlay() {
  const auto out =
      run_overlay({20, 30, 80, 60, 100, 15, 150, 100, 0, 0, 0, 0}, {0.87F, 0.5F, 0}, {1, 0, 0}, 2);
  if (!out) return;
  for (const auto* metadata : {&out->overlay.sample_metadata(), &out->labels.sample_metadata()}) {
    VERIFY_MSG(metadata->capture_timestamp_ns == kOverlayCaptured.count(),
               "overlay layers keep the detections' capture time, not " +
                   std::to_string(metadata->capture_timestamp_ns) + " ns");
  }
  VERIFY(out->overlay.metadata().encoding == holoscan::schema::ImageEncoding_RGBA8);
  const auto& image = out->overlay.tensor(holoscan::schema::ImageTensorFields::data);
  VERIFY(image.shape() == (std::vector<std::int64_t>{100, 200, 4}));
  using Rgba = std::array<std::uint8_t, 4>;
  constexpr Rgba kClass0{230, 25, 75, 255};
  constexpr Rgba kClass1{60, 180, 75, 255};
  constexpr Rgba kClear{0, 0, 0, 0};
  // The first box's edges, 2 px wide inside it, and its clear inside.
  VERIFY(pixel(image, 20, 45) == kClass1 && pixel(image, 21, 45) == kClass1);
  VERIFY(pixel(image, 22, 45) == kClear && pixel(image, 19, 45) == kClear);
  VERIFY(pixel(image, 79, 45) == kClass1 && pixel(image, 78, 45) == kClass1);
  VERIFY(pixel(image, 50, 30) == kClass1 && pixel(image, 50, 59) == kClass1);
  VERIFY(pixel(image, 50, 45) == kClear && pixel(image, 50, 29) == kClear);
  // The second box, in another color, its bottom edge on the image's last rows.
  VERIFY(pixel(image, 100, 50) == kClass0 && pixel(image, 125, 99) == kClass0);
  VERIFY(pixel(image, 10, 10) == kClear);

  VERIFY(out->labels.shape() ==
         (std::vector<std::int64_t>{6, static_cast<std::int64_t>(kOverlayRowBytes)}));
  const auto [shadow, shadow_text] = label_row(out->labels, 0);
  const auto [first, first_text] = label_row(out->labels, 1);
  const auto [second_shadow, second_shadow_text] = label_row(out->labels, 2);
  const auto [second, second_text] = label_row(out->labels, 3);
  VERIFY(first_text == "class 1 0.87" && shadow_text == first_text);
  VERIFY(second_text == "person 0.50" && second_shadow_text == second_text);
  // Above the box, in its color; the shadow black and a little offset.
  VERIFY(first.color == 0xFF4BB43CU && shadow.color == 0xFF000000U);
  VERIFY(std::abs(first.x - 22.0F / 200) < 1e-6F && std::abs(first.y - 10.0F / 100) < 1e-6F);
  VERIFY(shadow.x > first.x && shadow.y > first.y);
  // Without room above the box, just inside its top.
  VERIFY(std::abs(second.y - 17.0F / 100) < 1e-6F && second.color == 0xFF4B19E6U);
  for (std::size_t row = 4; row < 6; ++row) {
    VERIFY(label_row(out->labels, row).second.empty());
  }
}

// No detections: a fully transparent overlay and no labels, so the previous
// frame's boxes vanish.
void check_overlay_empty() {
  const auto out =
      run_overlay({20, 30, 80, 60, 0, 0, 0, 0, 0, 0, 0, 0}, {0.87F, 0, 0}, {1, 0, 0}, 0);
  if (!out) return;
  const auto image = out->overlay.tensor(holoscan::schema::ImageTensorFields::data).bytes();
  VERIFY(image.size() == 200U * 100U * 4U);
  VERIFY(std::all_of(image.begin(), image.end(), [](std::byte b) { return b == std::byte{0}; }));
  const auto labels = out->labels.bytes();
  VERIFY(std::all_of(labels.begin(), labels.end(), [](std::byte b) { return b == std::byte{0}; }));
}
#endif

}  // namespace
}  // namespace holoscan::yolo26

int main(int argc, char** argv) {
  namespace yd = holoscan::yolo26;
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " DIR\n";
    return 2;
  }
  yd::g_directory = argv[1];
  std::filesystem::create_directories(yd::g_directory);
  // Build the stub's engines before any run, as the operator asks: a Jetson
  // can take longer than the harness lets a run start.
  for (const int size : {640, 320}) {
    yd::prepare_engine(yd::stub_config(size));
  }
  using yd::PixelFormat;
  using yd::test::Memory;
  std::vector<yd::test::TestCase> cases{
      {"RGB8 from the GPU, wide",
       [] { yd::check_detections(PixelFormat::kRgb8, Memory::kDevice, 1280, 720, 640); }},
      {"BGR8 from the GPU, tall",
       [] { yd::check_detections(PixelFormat::kBgr8, Memory::kDevice, 333, 1000, 640); }},
      {"RGBA8 from host memory, odd padding",
       [] { yd::check_detections(PixelFormat::kRgba8, Memory::kHost, 1000, 333, 640); }},
      {"BGRA8 from pinned memory, input 320",
       [] { yd::check_detections(PixelFormat::kBgra8, Memory::kPinned, 1920, 1080, 320); }},
      {"small image, upscaled",
       [] { yd::check_detections(PixelFormat::kRgb8, Memory::kHost, 100, 64, 640); }},
      {"mislabeled channels swap the classes", yd::check_mislabeled_channels},
      {"threshold and capacity", yd::check_threshold_and_capacity},
      {"image size changes", yd::check_size_change},
      {"rejects unusable images", yd::check_rejects_images},
      {"rejects unusable models", yd::check_rejects_models},
      {"rejects unusable settings", yd::check_rejects_settings},
      {"CUDA graphs change no output", yd::check_cuda_graphs_change_nothing},
  };
#if HOLOSCAN_YOLO26_WITH_OVERLAY
  cases.push_back({"overlay boxes and labels", yd::check_overlay});
  cases.push_back({"overlay clears without detections", yd::check_overlay_empty});
#endif
  return yd::test::run(cases);
}
