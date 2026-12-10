// SPDX-FileCopyrightText: Copyright (c) 2026 zozo
// SPDX-License-Identifier: Apache-2.0
//
// YOLO26 Detection: images in, object detections out, on the GPU. A source
// (synthetic frames with known detections, JPEG and PPM files, or a webcam)
// feeds Yolo26DetectionOp, or with --task segment Yolo26SegmentationOp,
// whose detections (and masks) a reporter checks, prints, times and
// optionally draws onto the images, which it writes as PPM files. A HoloViz
// window can show the frames with their detections drawn over them, or
// HoloViz can render them offscreen, where each render is checked.

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/managed_shutdown_signals.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/run_session.hpp>
#include <holoscan/logger/logger.hpp>
#include <holoscan/time/realtime_clock.hpp>
#if YOLO26_DETECTION_ENABLE_VISUALIZATION
#include <holoscan/visualization/holoviz_op.hpp>
#include <holoscan/yolo26/yolo26_overlay_op.hpp>
#include <holoscan/yolo26/yolo26_segmentation_overlay_op.hpp>
#endif

#include <holoscan/yolo26/stub_model.hpp>
#include <holoscan/yolo26/synthetic_scene.hpp>
#include <holoscan/yolo26/yolo26_detection_op.hpp>
#include <holoscan/yolo26/yolo26_segmentation_op.hpp>

#include "detection_report_op.hpp"
#include "edges.hpp"
#include "expectations.hpp"
#include "image_files.hpp"
#include "image_sources.hpp"
#include "render_check_op.hpp"

namespace {

using std::chrono_literals::operator""ms;
namespace app = yolo26_app;
namespace y26 = holoscan::yolo26;

constexpr std::string_view kAppName = "yolo26_detection";
constexpr std::string_view kStubModel = "stub";

enum class Source { kSynthetic, kFiles, kCamera };
enum class DisplayMode { kAuto, kOn, kOff, kOffscreen };
enum class Task { kDetect, kSegment };

// The masks' opacity in the display.
constexpr std::uint8_t kMaskAlpha = 110;

struct Options {
  Source source{Source::kSynthetic};
  std::filesystem::path images;
  // Found by validate() for --source files.
  std::vector<std::filesystem::path> image_files;
  std::filesystem::path device{"/dev/video0"};
  bool loop{false};
  std::optional<std::uint32_t> count;
  std::uint32_t period_ms{33};
  std::optional<int> width;
  std::optional<int> height;
  y26::PixelFormat encoding{y26::PixelFormat::kRgb8};
  bool host_input{false};
  Task task{Task::kDetect};
  std::string model;
  int input_size{640};
  float score_threshold{0.25F};
  // 300 to detect, 32 to segment, unless set.
  std::optional<int> max_detections;
  std::optional<float> mask_threshold;
  std::optional<int> num_classes;
  bool fp16{false};
  std::filesystem::path labels_file;
  std::vector<std::string> labels;
  std::filesystem::path expect_file;
  std::vector<app::Expectation> expectations;
  float expect_iou{0.8F};
  std::filesystem::path image_dir;
  std::optional<bool> verify;
  std::uint32_t timeout_seconds{120};
  std::uint32_t startup_timeout_seconds{900};
  DisplayMode display{DisplayMode::kAuto};
  bool compile_only{false};
  bool help{false};
};

bool env_set(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr && *value != '\0';
}

bool display_available() {
  return env_set("DISPLAY") || (env_set("WAYLAND_DISPLAY") && env_set("XDG_RUNTIME_DIR"));
}

bool parse_bool(std::string_view value, std::string_view option) {
  if (value == "true") return true;
  if (value == "false") return false;
  throw std::invalid_argument(std::string(option) + " requires true or false");
}

template <typename T>
T parse_number(std::string_view value, std::string_view option) {
  T result{};
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
  if (error != std::errc() || end != value.data() + value.size()) {
    throw std::invalid_argument(std::string(option) + " requires a number, got '" +
                                std::string(value) + "'");
  }
  return result;
}

y26::PixelFormat parse_encoding(std::string_view value) {
  if (value == "rgb8") return y26::PixelFormat::kRgb8;
  if (value == "bgr8") return y26::PixelFormat::kBgr8;
  if (value == "rgba8") return y26::PixelFormat::kRgba8;
  if (value == "bgra8") return y26::PixelFormat::kBgra8;
  throw std::invalid_argument("--encoding must be rgb8, bgr8, rgba8 or bgra8");
}

Options parse_args(int argc, char** argv) {
  Options opts;
  for (int i = 1; i < argc; ++i) {
    const std::string_view option{argv[i]};
    if (option == "--help" || option == "-h") {
      opts.help = true;
      return opts;
    }
    if (i + 1 >= argc) {
      throw std::invalid_argument("missing value for " + std::string(option));
    }
    const std::string_view value{argv[++i]};
    if (option == "--source") {
      if (value == "synthetic") {
        opts.source = Source::kSynthetic;
      } else if (value == "files") {
        opts.source = Source::kFiles;
      } else if (value == "camera") {
        opts.source = Source::kCamera;
      } else {
        throw std::invalid_argument("--source must be synthetic, files or camera");
      }
    } else if (option == "--images") {
      opts.images = value;
    } else if (option == "--device") {
      opts.device = value;
    } else if (option == "--loop") {
      opts.loop = parse_bool(value, option);
    } else if (option == "--count") {
      opts.count = parse_number<std::uint32_t>(value, option);
    } else if (option == "--period-ms") {
      opts.period_ms = parse_number<std::uint32_t>(value, option);
    } else if (option == "--width") {
      opts.width = parse_number<int>(value, option);
    } else if (option == "--height") {
      opts.height = parse_number<int>(value, option);
    } else if (option == "--encoding") {
      opts.encoding = parse_encoding(value);
    } else if (option == "--host-input") {
      opts.host_input = parse_bool(value, option);
    } else if (option == "--task") {
      if (value == "detect") {
        opts.task = Task::kDetect;
      } else if (value == "segment") {
        opts.task = Task::kSegment;
      } else {
        throw std::invalid_argument("--task must be detect or segment");
      }
    } else if (option == "--mask-threshold") {
      opts.mask_threshold = parse_number<float>(value, option);
    } else if (option == "--model") {
      opts.model = value;
    } else if (option == "--input-size") {
      opts.input_size = parse_number<int>(value, option);
    } else if (option == "--score-threshold") {
      opts.score_threshold = parse_number<float>(value, option);
    } else if (option == "--max-detections") {
      opts.max_detections = parse_number<int>(value, option);
    } else if (option == "--num-classes") {
      opts.num_classes = parse_number<int>(value, option);
    } else if (option == "--fp16") {
      opts.fp16 = parse_bool(value, option);
    } else if (option == "--labels") {
      opts.labels_file = value;
    } else if (option == "--expect") {
      opts.expect_file = value;
    } else if (option == "--expect-iou") {
      opts.expect_iou = parse_number<float>(value, option);
    } else if (option == "--image-dir") {
      opts.image_dir = value;
    } else if (option == "--verify") {
      opts.verify = parse_bool(value, option);
    } else if (option == "--timeout-seconds") {
      opts.timeout_seconds = parse_number<std::uint32_t>(value, option);
    } else if (option == "--startup-timeout-seconds") {
      opts.startup_timeout_seconds = parse_number<std::uint32_t>(value, option);
    } else if (option == "--display") {
      opts.display = value == "auto"             ? DisplayMode::kAuto
                     : value == "offscreen"      ? DisplayMode::kOffscreen
                     : parse_bool(value, option) ? DisplayMode::kOn
                                                 : DisplayMode::kOff;
    } else if (option == "--compile-only") {
      opts.compile_only = parse_bool(value, option);
    } else {
      throw std::invalid_argument("unknown option: " + std::string(option));
    }
  }
  return opts;
}

void usage(const char* argv0) {
  std::cout
      << "Usage: " << argv0
      << " --model PATH|stub [options]\n"
         "Model:\n"
         "  --task detect|segment      Detect objects, or segment them too with a YOLO26\n"
         "                             segmentation model (default: detect)\n"
         "  --model PATH|stub          An end-to-end YOLO26 .onnx export (its TensorRT engine is\n"
         "                             built once and cached beside it) or a TensorRT engine;\n"
         "                             'stub' writes and uses a stand-in model with known\n"
         "                             detections (and masks), which needs no download\n"
         "  --input-size N             The model's input side, a multiple of 32 (default: 640)\n"
         "  --score-threshold F        Minimum score in [0, 1] (default: 0.25)\n"
         "  --max-detections N         Detections kept per image (default: 300; segment: 32)\n"
         "  --mask-threshold F         Mask probability a pixel needs, in (0, 1) (segment;\n"
         "                             default: 0.5)\n"
         "  --num-classes N            The model's classes (default: 80; stub: 2)\n"
         "  --fp16 true|false          Build the engine with FP16 allowed (default: false)\n"
         "  --labels FILE              Class names, one per line, for printing\n"
         "Input:\n"
         "  --source synthetic|files|camera\n"
         "                             Synthetic frames, image files, or a V4L2 webcam\n"
         "                             (default: synthetic)\n"
         "  --images PATH              A JPEG or PPM file, or a folder of them, in name order\n"
         "  --device PATH              The webcam (default: /dev/video0)\n"
         "  --loop true|false          Repeat the files until --count frames (default: false)\n"
         "  --count N                  Frames (default: 100 synthetic, every file once,\n"
         "                             camera until Ctrl+C)\n"
         "  --period-ms N              Source period, 1..1000 ms (default: 33)\n"
         "  --encoding rgb8|bgr8|rgba8|bgra8\n"
         "                             Image encoding (default: rgb8; files: rgb8 or bgr8)\n"
         "  --width N --height N       Synthetic frame size (default: 1280x720), or a YUYV\n"
         "                             size the camera offers (default: 640x480)\n"
         "  --host-input true|false    Send synthetic frames in host memory (default: false)\n"
         "Output:\n"
         "  --verify true|false        Check synthetic frames against their known detections\n"
         "                             (default: true with --model stub)\n"
         "  --expect FILE              Lines of image,class_id,x1,y1,x2,y2: detections the\n"
         "                             named files must yield\n"
         "  --expect-iou F             Overlap an expected box needs (default: 0.8)\n"
         "  --image-dir DIR            Write each frame with its boxes as\n"
         "                             DIR/detections_NNNNNN.ppm\n"
         "  --display auto|true|false|offscreen\n"
         "                             Show the frames with their detections in a HoloViz\n"
         "                             window, for synthetic frames and the camera (default:\n"
         "                             auto, on for the camera when a display is available);\n"
         "                             offscreen renders synthetic frames with the stub model\n"
         "                             into GPU memory and checks every render\n"
         "  --compile-only true|false  Build and check the graph without running it\n"
         "  --timeout-seconds N        Fail when no result arrives for N seconds plus two\n"
         "                             source periods (default: 120)\n"
         "  --startup-timeout-seconds N\n"
         "                             The same before the first result, which waits for the\n"
         "                             engine build (default: 900)\n";
}

bool is_stub(const Options& opts) { return opts.model == kStubModel; }

bool segment(const Options& opts) { return opts.task == Task::kSegment; }

int max_detections(const Options& opts) {
  return opts.max_detections.value_or(segment(opts) ? 32 : 300);
}

// Synthetic frames, or the camera's once validate() has set its size.
int frame_width(const Options& opts) { return opts.width.value_or(1280); }
int frame_height(const Options& opts) { return opts.height.value_or(720); }

app::SyntheticImageSourceConfig synthetic_source_config(const Options& opts) {
  return app::SyntheticImageSourceConfig{.width = frame_width(opts),
                                         .height = frame_height(opts),
                                         .count = opts.count.value_or(0),
                                         .period = std::chrono::milliseconds(opts.period_ms),
                                         .format = opts.encoding,
                                         .device_output = !opts.host_input};
}

app::ImageFileSourceConfig file_source_config(const Options& opts) {
  return app::ImageFileSourceConfig{.files = opts.image_files,
                                    .count = opts.count.value_or(0),
                                    .loop = opts.loop,
                                    .period = std::chrono::milliseconds(opts.period_ms),
                                    .bgr = opts.encoding == y26::PixelFormat::kBgr8};
}

app::CameraSourceConfig camera_source_config(const Options& opts) {
  return app::CameraSourceConfig{.device = opts.device,
                                 .width = frame_width(opts),
                                 .height = frame_height(opts),
                                 .count = opts.count.value_or(0)};
}

// The detector's settings; the stub's model path is filled in by execute().
y26::Yolo26DetectionConfig detection_config(const Options& opts) {
  return y26::Yolo26DetectionConfig{
      .model = is_stub(opts) ? std::filesystem::path("yolo26_stub.onnx")
                             : std::filesystem::path(opts.model),
      .input_size = opts.input_size,
      .score_threshold = opts.score_threshold,
      .max_detections = max_detections(opts),
      .num_classes = opts.num_classes.value_or(is_stub(opts) ? y26::kStubClasses : 80),
      .fp16 = opts.fp16};
}

// The segmenter's settings, for images up to the largest the source gives;
// the stub's model path is filled in by execute().
y26::Yolo26SegmentationConfig segmentation_config(const Options& opts) {
  int width = frame_width(opts);
  int height = frame_height(opts);
  if (opts.source == Source::kFiles) {
    width = 1;
    height = 1;
    for (const auto& file : opts.image_files) {
      const app::ImageFileInfo info = app::read_image_info(file);
      width = std::max(width, info.width);
      height = std::max(height, info.height);
    }
  }
  return y26::Yolo26SegmentationConfig{
      .model = is_stub(opts) ? std::filesystem::path("yolo26_seg_stub.onnx")
                             : std::filesystem::path(opts.model),
      .input_size = opts.input_size,
      .score_threshold = opts.score_threshold,
      .max_detections = max_detections(opts),
      .num_classes = opts.num_classes.value_or(is_stub(opts) ? y26::kStubClasses : 80),
      .mask_threshold = opts.mask_threshold.value_or(0.5F),
      .max_image_width = width,
      .max_image_height = height,
      .fp16 = opts.fp16};
}

void validate(Options& opts) {
  if (opts.model.empty()) {
    throw std::invalid_argument("--model is required: a YOLO26 .onnx file, an engine, or stub");
  }
  if (!is_stub(opts)) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(opts.model, error)) {
      throw std::invalid_argument("--model: no such file: " + opts.model +
                                  "; see the README to prepare the model, or use --model stub");
    }
  } else if (opts.num_classes && *opts.num_classes != y26::kStubClasses) {
    throw std::invalid_argument("the stub model has 2 classes; drop --num-classes");
  }
  if (opts.period_ms == 0 || opts.period_ms > 1000 || opts.timeout_seconds == 0 ||
      opts.startup_timeout_seconds == 0) {
    throw std::invalid_argument(
        "--period-ms must be 1..1000, and --timeout-seconds and --startup-timeout-seconds "
        "positive");
  }
  if (opts.source == Source::kFiles) {
    if (opts.images.empty()) {
      throw std::invalid_argument("--source files needs --images PATH");
    }
    if (opts.width || opts.height || opts.host_input) {
      throw std::invalid_argument("--width, --height and --host-input apply to synthetic frames");
    }
    if (opts.encoding != y26::PixelFormat::kRgb8 && opts.encoding != y26::PixelFormat::kBgr8) {
      throw std::invalid_argument("image files are decoded as rgb8 or bgr8");
    }
    if (opts.verify.value_or(false)) {
      throw std::invalid_argument("--verify checks synthetic frames; use --expect for files");
    }
    opts.verify = false;
    try {
      opts.image_files = app::list_image_files(opts.images);
      for (const auto& file : opts.image_files) {
        (void)app::read_image_info(file);
      }
    } catch (const std::runtime_error& error) {
      throw std::invalid_argument(error.what());
    }
    if (!opts.count) {
      opts.count = static_cast<std::uint32_t>(opts.image_files.size());
    }
    if (*opts.count == 0) {
      throw std::invalid_argument("--count must be positive");
    }
    app::validate_config(file_source_config(opts));
  } else if (opts.source == Source::kCamera) {
    if (!opts.images.empty() || opts.loop) {
      throw std::invalid_argument("--images and --loop need --source files");
    }
    if (!opts.expect_file.empty() || opts.verify.value_or(false)) {
      throw std::invalid_argument("--expect and --verify do not apply to the camera");
    }
    if (opts.host_input || opts.encoding != y26::PixelFormat::kRgb8) {
      throw std::invalid_argument("the camera gives rgb8 frames in host memory");
    }
    if (opts.count && *opts.count == 0) {
      throw std::invalid_argument("--count must be positive");
    }
    opts.verify = false;
    opts.width = opts.width.value_or(640);
    opts.height = opts.height.value_or(480);
    app::check_camera(camera_source_config(opts));
  } else {
    if (!opts.images.empty() || opts.loop) {
      throw std::invalid_argument("--images and --loop need --source files");
    }
    if (!opts.expect_file.empty()) {
      throw std::invalid_argument("--expect applies to image files");
    }
    if (opts.verify.value_or(false) && !is_stub(opts)) {
      throw std::invalid_argument(
          "--verify needs --model stub: only its detections of synthetic frames are known");
    }
    opts.verify = opts.verify.value_or(is_stub(opts));
    if (!opts.count) {
      opts.count = 100;
    }
    if (*opts.count == 0) {
      throw std::invalid_argument("--count must be positive");
    }
    app::validate_config(synthetic_source_config(opts));
  }
  if (!(opts.expect_iou > 0.0F && opts.expect_iou <= 1.0F)) {
    throw std::invalid_argument("--expect-iou must be in (0, 1]");
  }
  try {
    if (!opts.labels_file.empty()) {
      opts.labels = app::read_labels(opts.labels_file);
    }
    if (!opts.expect_file.empty()) {
      opts.expectations = app::read_expectations(opts.expect_file);
    }
  } catch (const std::runtime_error& error) {
    throw std::invalid_argument(error.what());
  }
  if (!opts.image_dir.empty()) {
    std::error_code error;
    if (!std::filesystem::is_directory(opts.image_dir, error)) {
      throw std::invalid_argument("--image-dir is not a directory: " + opts.image_dir.string() +
                                  (error ? " (" + error.message() + ")" : ""));
    }
  }
  if (segment(opts)) {
    y26::validate_config(segmentation_config(opts));
  } else {
    if (opts.mask_threshold) {
      throw std::invalid_argument("--mask-threshold needs --task segment");
    }
    y26::validate_config(detection_config(opts));
  }

  // The display: on for the camera when a display is available, unless set.
  if (opts.display == DisplayMode::kAuto) {
    opts.display = YOLO26_DETECTION_ENABLE_VISUALIZATION && opts.source == Source::kCamera &&
                           display_available()
                       ? DisplayMode::kOn
                       : DisplayMode::kOff;
  }
  if (opts.display == DisplayMode::kOffscreen) {
    if (opts.source != Source::kSynthetic || !is_stub(opts) ||
        opts.encoding != y26::PixelFormat::kRgb8) {
      throw std::invalid_argument(
          "--display offscreen renders rgb8 synthetic frames with --model stub, whose renders "
          "it checks");
    }
    if (!YOLO26_DETECTION_ENABLE_VISUALIZATION) {
      throw std::invalid_argument("--display needs a build with visualization enabled");
    }
  }
  if (opts.display == DisplayMode::kOn) {
    if (opts.source == Source::kFiles || opts.encoding != y26::PixelFormat::kRgb8) {
      throw std::invalid_argument("--display shows rgb8 synthetic frames and the camera");
    }
    if (!YOLO26_DETECTION_ENABLE_VISUALIZATION) {
      throw std::invalid_argument("--display needs a build with visualization enabled");
    }
    if (!display_available() && !opts.compile_only) {
      throw std::invalid_argument(
          "the display needs a display server; set DISPLAY or add --display false");
    }
  }
}

double percentile(std::vector<double> values, double fraction) {
  if (values.empty()) {
    return 0.0;
  }
  std::sort(values.begin(), values.end());
  const auto index = static_cast<std::size_t>(fraction * static_cast<double>(values.size() - 1));
  return values[index];
}

using SignalDomain = holoscan::expected<holoscan::ManagedShutdownSignals, holoscan::Error>;

int execute(const Options& opts, SignalDomain& signals) {
  // The selected task's settings; the stub is written to the working
  // directory, where its engine is cached beside it.
  std::optional<y26::Yolo26DetectionConfig> detection;
  std::optional<y26::Yolo26SegmentationConfig> segmentation;
  if (segment(opts)) {
    segmentation = segmentation_config(opts);
    if (is_stub(opts)) {
      segmentation->model =
          y26::write_stub_segmentation_model(std::filesystem::current_path(), opts.input_size);
    }
  } else {
    detection = detection_config(opts);
    if (is_stub(opts)) {
      detection->model = y26::write_stub_model(std::filesystem::current_path(), opts.input_size);
    }
  }
  const int capacity = max_detections(opts);

  holoscan::Graph graph{std::string(kAppName)};
  // Frames the run expects; 0 for a camera that runs until stopped.
  const std::uint32_t frames = opts.count.value_or(0);
  auto report = std::make_shared<app::DetectionReport>();
  // The camera runs in real time, the other sources losslessly (edges.hpp).
  const bool realtime = opts.source == Source::kCamera;
  // Lossless, the whole graph runs on one worker (below), and the synthetic
  // and file sources send a frame only once the reporter is done with the one
  // before. A blocking edge refuses a frame its consumer has no room for, and
  // the detector cannot send a refused frame again. One frame in flight fits
  // the depth of two that every input declares in its operator's setup(): the
  // frame being reported, which keeps its place until its compute() returns,
  // and the next. The reporter's count of frames done is the signal, read by
  // the source: an edge back from the reporter to the source would carry it
  // as data, but the SDK refuses a graph with a cycle (GRAPH_DIRECT_CYCLE).
  const std::shared_ptr<const std::atomic<std::uint32_t>> done(report, &report->frames);
  const holoscan::Output<holoscan::schema::ImageT>* image_out = nullptr;
  if (opts.source == Source::kSynthetic) {
    auto config = synthetic_source_config(opts);
    config.done = done;
    image_out = &graph.op<app::SyntheticImageSourceOp>("source", std::move(config))->image;
  } else if (opts.source == Source::kFiles) {
    auto config = file_source_config(opts);
    config.done = done;
    image_out = &graph.op<app::ImageFileSourceOp>("source", std::move(config))->image;
  } else {
    image_out = &graph.op<app::CameraSourceOp>("source", camera_source_config(opts))->image;
  }
  // The detector's outputs: Yolo26DetectionOp's, or Yolo26SegmentationOp's,
  // which add the masks and the label image.
  struct DetectorPorts {
    const holoscan::Input<holoscan::schema::ImageT>* image;
    const holoscan::Output<holoscan::Tensor>* boxes;
    const holoscan::Output<holoscan::Tensor>* scores;
    const holoscan::Output<holoscan::Tensor>* class_ids;
    const holoscan::Output<holoscan::Tensor>* count;
    const holoscan::Output<holoscan::Tensor>* masks;
    const holoscan::Output<holoscan::Tensor>* label_image;
  } detector{};
  if (segmentation) {
    auto op = graph.op<y26::Yolo26SegmentationOp>("detector", *segmentation);
    detector = DetectorPorts{&op->image, &op->boxes, &op->scores,     &op->class_ids,
                             &op->count, &op->masks, &op->label_image};
  } else {
    auto op = graph.op<y26::Yolo26DetectionOp>("detector", *detection);
    detector = DetectorPorts{&op->image, &op->boxes, &op->scores, &op->class_ids,
                             &op->count, nullptr,    nullptr};
  }

  std::optional<app::SyntheticTruth> truth;
  if (opts.source == Source::kSynthetic && opts.verify.value_or(false)) {
    truth = app::SyntheticTruth{
        .width = frame_width(opts), .height = frame_height(opts), .input_size = opts.input_size};
  }
  auto reporter = graph.op<app::DetectionReportOp>(
      "report", app::DetectionReportConfig{.report = report,
                                           .expected_frames = frames,
                                           .realtime = realtime,
                                           .max_detections = capacity,
                                           .segmentation = segment(opts),
                                           .truth = truth,
                                           .files = opts.source == Source::kFiles
                                                        ? opts.image_files
                                                        : std::vector<std::filesystem::path>{},
                                           .expectations = opts.expectations,
                                           .expect_iou = opts.expect_iou,
                                           .labels = opts.labels,
                                           .print = opts.source == Source::kFiles,
                                           .image_dir = opts.image_dir});

  // Lossless, every frame is detected and reported, in order. In real time,
  // the detector takes the newest frame and the reporter the newest
  // detections; the reporter pairs them with their frame by capture time, so
  // its images keep a few frames.
  const holoscan::ConnectionOptions edge = realtime ? app::newest() : app::lossless();
  graph.add_flow(*image_out, *detector.image, edge);
  graph.add_flow(*detector.boxes, reporter->boxes, edge);
  graph.add_flow(*detector.scores, reporter->scores, edge);
  graph.add_flow(*detector.class_ids, reporter->class_ids, edge);
  graph.add_flow(*detector.count, reporter->count, edge);
  if (segment(opts)) {
    graph.add_flow(*detector.masks, reporter->masks, edge);
    graph.add_flow(*detector.label_image, reporter->label_image, edge);
  }
  if (!opts.image_dir.empty()) {
    graph.add_flow(*image_out, reporter->image, realtime ? app::recent_frames() : app::lossless());
  }

  // GPU outputs are on device 0.
  holoscan::CompileOptions compile_options;
  const auto on_gpu = [&compile_options](std::string op, std::string port) {
    compile_options.deployment.bind_tensor_output_device(
        holoscan::TensorOutputDevicePlacement{.operator_path = std::move(op),
                                              .output_port = std::move(port),
                                              .device = holoscan::DeviceId{0}});
  };
  auto render_report = std::make_shared<app::RenderReport>();
#if YOLO26_DETECTION_ENABLE_VISUALIZATION
  if (opts.display == DisplayMode::kOn || opts.display == DisplayMode::kOffscreen) {
    namespace viz = holoscan::visualization;
    const bool offscreen = opts.display == DisplayMode::kOffscreen;
    const auto width = static_cast<std::uint32_t>(frame_width(opts));
    const auto height = static_cast<std::uint32_t>(frame_height(opts));
    viz::LayerStack layers;
    layers.add_image_layer("video", viz::ImageLayerDesc{.format = viz::ImageFormat::kR8G8B8Unorm,
                                                        .max_width = width,
                                                        .max_height = height});
    // HoloViz blends RGBA image layers by their alpha, so the boxes (and
    // masks) go over the video.
    layers.add_image_layer("boxes", viz::ImageLayerDesc{.format = viz::ImageFormat::kR8G8B8A8Unorm,
                                                        .max_width = width,
                                                        .max_height = height});
    layers.add_text_layer(
        "labels", viz::TextLayerDesc{.max_glyphs = 2U * static_cast<std::uint32_t>(capacity) *
                                                   y26::kOverlayLabelBytes,
                                     .normalized_coordinates = true});
    viz::SinkDesc sink =
        viz::WindowSinkDesc{.title = segment(opts) ? "YOLO26 Segmentation" : "YOLO26 Detection",
                            .width = width,
                            .height = height};
    if (offscreen) {
      sink = viz::CudaSinkDesc{
          .width = width, .height = height, .format = viz::ImageFormat::kR8G8B8A8Unorm};
    }
    // Draw when the boxes arrive, over the newest image, which is theirs;
    // triggering on the image would draw the previous frame's boxes. An image
    // or label layer older than this is not drawn: four periods cover the
    // detector's latency, as the four frames of recent_frames() do, and 250 ms
    // keeps a fast source's layers from vanishing on one slow frame.
    const auto max_input_age =
        std::max(4 * std::chrono::milliseconds(opts.period_ms), std::chrono::milliseconds{250});
    auto visualizer = graph.op<viz::HolovizOp>(
        "holoviz", std::move(layers), std::move(sink),
        viz::HolovizOpOptions{.trigger = viz::LayerTrigger{1}, .max_input_age = max_input_age});
    // Real time in either mode: the display keeps the newest sample and never
    // holds back the detector. Its video is a layer that does not trigger a
    // frame, which HoloViz pairs with the boxes by taking the newest image no
    // newer than them: that image must still be queued when the boxes arrive,
    // or it falls back to an older one, so it keeps a few frames.
    graph.add_flow(*image_out, visualizer->image_layer_input(0), app::recent_frames());
    const holoscan::Output<holoscan::schema::ImageT>* overlay_image = nullptr;
    const holoscan::Output<holoscan::Tensor>* overlay_labels = nullptr;
    if (segment(opts)) {
      auto overlay = graph.op<y26::Yolo26SegmentationOverlayOp>(
          "overlay", y26::Yolo26SegmentationOverlayConfig{.width = frame_width(opts),
                                                          .height = frame_height(opts),
                                                          .max_detections = capacity,
                                                          .labels = opts.labels,
                                                          .mask_alpha = kMaskAlpha});
      graph.add_flow(*detector.boxes, overlay->boxes, app::newest());
      graph.add_flow(*detector.scores, overlay->scores, app::newest());
      graph.add_flow(*detector.class_ids, overlay->class_ids, app::newest());
      graph.add_flow(*detector.count, overlay->count, app::newest());
      graph.add_flow(*detector.label_image, overlay->label_image, app::newest());
      overlay_image = &overlay->overlay;
      overlay_labels = &overlay->labels;
    } else {
      auto overlay = graph.op<y26::Yolo26OverlayOp>(
          "overlay", y26::Yolo26OverlayConfig{.width = frame_width(opts),
                                              .height = frame_height(opts),
                                              .max_detections = capacity,
                                              .labels = opts.labels});
      graph.add_flow(*detector.boxes, overlay->boxes, app::newest());
      graph.add_flow(*detector.scores, overlay->scores, app::newest());
      graph.add_flow(*detector.class_ids, overlay->class_ids, app::newest());
      graph.add_flow(*detector.count, overlay->count, app::newest());
      overlay_image = &overlay->overlay;
      overlay_labels = &overlay->labels;
    }
    graph.add_flow(*overlay_image, visualizer->image_layer_input(1), app::newest());
    graph.add_flow(*overlay_labels, visualizer->tensor_layer_input(2), app::newest());
    if (offscreen) {
      // Every render is checked; one the check is still busy with gives way
      // to the newest.
      auto render_check = graph.op<app::RenderCheckOp>(
          "render_check", app::RenderCheckConfig{.report = render_report,
                                                 .width = frame_width(opts),
                                                 .height = frame_height(opts),
                                                 .frames = frames,
                                                 .masks = segment(opts),
                                                 .mask_alpha = kMaskAlpha,
                                                 .image_dir = opts.image_dir});
      graph.add_flow(visualizer->output(), render_check->rendered, app::newest());
      on_gpu("holoviz", "output");
    }
  }
#endif
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));

  for (const char* port : {"boxes", "scores", "class_ids", "count"}) {
    on_gpu("detector", port);
  }
  if (segment(opts)) {
    on_gpu("detector", "masks");
    on_gpu("detector", "label_image");
  }
  if (opts.source == Source::kFiles || (opts.source == Source::kSynthetic && !opts.host_input)) {
    on_gpu("source", "image");
  }
  // A lossless graph runs on one worker, one operator at a time: across
  // workers, a producer runs while its consumer's blocking queue is full, and
  // what it sends is refused (see holoscan-messages' README). The camera's
  // drop-oldest graph is left to the automatic partitioning, so that its
  // stages overlap.
  if (!realtime) {
    graph.partition(std::string(kAppName)).include_all();
  }
  const auto plan = holoscan::compile(graph, std::move(compile_options));
  // Warnings on an accepted plan, as well as the reasons for a rejected one.
  if (!plan.diagnostics().empty()) {
    std::cerr << holoscan::format_diagnostics(plan.diagnostics(), plan.graph()) << '\n';
  }
  if (!plan.ok()) {
    return 1;
  }
  if (opts.compile_only) {
    std::cout << kAppName << ": plan=OK workers=" << plan.scheduler_plan().worker_count << '\n';
    return 0;
  }
  if (!signals) {
    // Profilers, sanitizers and preloaded libraries can start a thread before
    // main(); the SDK then refuses to take over SIGINT and SIGTERM.
    std::cerr << kAppName << ": warning: running without managed SIGINT/SIGTERM handling: "
              << holoscan::runtime_error_message(signals.error());
    if (signals.error().code == holoscan::ErrorCode::kInvalidArgument) {
      std::cerr << " (another thread was already running)";
    }
    std::cerr << "; an interrupt ends the process without a report\n";
  }
  // Build the TensorRT engine now rather than in start(): see prepare_engine().
  // The signal domain takes SIGINT and SIGTERM to the run, which starts after.
  std::cerr << kAppName
            << ": preparing the TensorRT engine (a first build takes a while); Ctrl+C takes "
               "effect once it is ready\n";
  if (segmentation) {
    y26::prepare_engine(*segmentation);
  } else {
    y26::prepare_engine(*detection);
  }
  auto session = signals ? holoscan::run_async(plan, *signals) : holoscan::run_async(plan);
  // The run times out when no result arrives for this long. Before the first
  // one, the detector may still be building its engine. The sums cannot
  // overflow: the period is at most 1000 ms (validate()).
  const auto margin = std::chrono::milliseconds(2 * opts.period_ms);
  const auto patience =
      std::chrono::steady_clock::duration(std::chrono::seconds(opts.timeout_seconds) + margin);
  const auto startup_patience = std::chrono::steady_clock::duration(
      std::chrono::seconds(opts.startup_timeout_seconds) + margin);
  std::uint32_t seen = 0;
  auto last_progress = std::chrono::steady_clock::now();
  std::optional<std::uint32_t> timed_out_after;
  while (session.is_running()) {
    std::this_thread::sleep_for(10ms);
    const auto now = std::chrono::steady_clock::now();
    if (const std::uint32_t reported = report->frames.load(); reported != seen) {
      seen = reported;
      last_progress = now;
    } else if (now - last_progress >= (seen == 0 ? startup_patience : patience)) {
      timed_out_after = seen == 0 ? opts.startup_timeout_seconds : opts.timeout_seconds;
      break;
    }
  }
  if (timed_out_after) {
    std::cerr << kAppName << ": timed out: no result for " << *timed_out_after << " s\n";
    session.request_stop();
    // A run stuck in an operator, on a GPU that no longer answers say, may
    // never stop: give up on it.
    if (!session.wait_for(std::chrono::seconds{10})) {
      std::cerr << kAppName << ": the run did not stop within 10 s; exiting\n" << std::flush;
      std::_Exit(1);
    }
  }
  session.wait();
  const holoscan::RunTermination termination = session.termination();
  // The SDK logs a failed run's diagnostics itself, unless its report or its
  // logger is turned down; show those of any other run, such as the warning a
  // stop request leaves.
  const bool sdk_reported = termination == holoscan::RunTermination::kFailed &&
                            holoscan::automatic_diagnostic_logging_enabled() &&
                            holoscan::log_level() <= holoscan::LogLevel::ERROR;
  if (!session.diagnostics().empty() && !sdk_reported) {
    std::cerr << holoscan::format_diagnostics(session.diagnostics(), plan.graph()) << '\n';
  }
  if (signals) {
    if (auto closed = signals->close(); !closed) {
      std::cerr << kAppName << ": warning: closing the signal domain failed: "
                << holoscan::runtime_error_message(closed.error()) << '\n';
    }
  }

  // A stop request (SIGINT, SIGTERM, a closed window) ends the run early;
  // that is not a failure, but not a pass either. For a live camera it is the
  // normal end, once it has reported a frame.
  const bool stopped = !timed_out_after && termination == holoscan::RunTermination::kStopped;
  // Files with nothing to compare against and no detection at all most likely
  // mean a wrong model, input size or threshold; they do not pass.
  const bool none_found = opts.source == Source::kFiles && opts.expectations.empty() &&
                          report->frames != 0 && report->detections == 0;
  if (none_found) {
    std::cerr << kAppName
              << ": warning: no detection in any image; check the model, its input size and the "
                 "score threshold\n";
  }
  // In real time, the frames that came while the detector or the reporter
  // was busy are skipped; the last one must arrive.
  const bool all_frames = realtime ? report->last_frame_id == frames : report->frames == frames;
  // Offscreen, at least one render arrived, and each showed a frame right.
  const std::uint32_t renders = render_report->renders.load();
  const bool renders_passed = opts.display != DisplayMode::kOffscreen ||
                              (renders != 0 && render_report->matched == renders);
  const bool passed = !timed_out_after && session.diagnostics().empty() &&
                      termination == holoscan::RunTermination::kRequestedCompleted && all_frames &&
                      report->passed() && !none_found && renders_passed;
  const std::vector<double>& latencies = report->latencies_ms;
  double mean = 0.0;
  for (const double value : latencies) {
    mean += value / static_cast<double>(latencies.size());
  }
  std::cout << std::fixed << std::setprecision(3) << kAppName
            << ": frames=" << report->frames.load();
  if (frames != 0) {
    std::cout << '/' << frames;
  }
  std::cout << " detections=" << report->detections;
  if (!latencies.empty()) {
    std::cout << " latency_ms: mean=" << mean << " p50=" << percentile(latencies, 0.5)
              << " p99=" << percentile(latencies, 0.99)
              << " max=" << *std::max_element(latencies.begin(), latencies.end());
  }
  if (!opts.image_dir.empty()) {
    std::cout << " files_written=" << report->files_written;
  }
  if (report->frame_gaps != 0) {
    std::cout << " frame_gaps=" << report->frame_gaps;
  }
  if (report->skipped != 0) {
    std::cout << " skipped=" << report->skipped;
  }
  if (report->verified) {
    std::cout << " truth: missed=" << report->missed << " extra=" << report->extra
              << " max_edge_error_px=" << report->max_edge_error;
  }
  if (report->masks_verified) {
    std::cout << " masks: missed=" << report->mask_misses << " min_iou=" << report->min_mask_iou
              << " label_errors=" << report->label_errors;
  }
  if (opts.display == DisplayMode::kOffscreen) {
    std::cout << " renders=" << renders << " renders_matched=" << render_report->matched;
  }
  if (report->expected != 0) {
    std::cout << " expected: matched=" << report->matched << '/' << report->expected;
  }
  std::cout << '\n'
            << kAppName << ": verdict="
            << (passed    ? "PASS"
                : stopped ? "STOPPED"
                          : "FAIL")
            << '\n';
  return passed || (stopped && frames == 0 && report->frames != 0) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) try {
  // Take over SIGINT and SIGTERM while this is the only thread; the SDK
  // refuses a process that already runs others.
  SignalDomain signals = holoscan::ManagedShutdownSignals::create();
  auto opts = parse_args(argc, argv);
  if (opts.help) {
    usage(argv[0]);
    return 0;
  }
  validate(opts);
  return execute(opts, signals);
} catch (const std::invalid_argument& error) {
  std::cerr << "error: " << error.what() << '\n';
  return 2;
} catch (const std::exception& error) {
  std::cerr << "error: " << error.what() << '\n';
  return 1;
}
