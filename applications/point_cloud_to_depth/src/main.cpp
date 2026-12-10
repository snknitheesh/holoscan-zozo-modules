// SPDX-FileCopyrightText: Copyright (c) 2026 zozo
// SPDX-License-Identifier: Apache-2.0
//
// Point Cloud to Depth: point clouds and a camera's info in, depth images
// out, on the GPU. A source (a synthetic cloud with known ground truth, or a
// folder of PLY files) feeds PointCloudToDepthOp, with the camera from a
// camera_info file through CameraInfoSourceOp (or, for the synthetic cloud,
// with every cloud), and a reporter checks, measures and optionally writes
// the depth and color images as PGM and PPM files.

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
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
#include <holoscan/messages/camera_info_input.hpp>
#include <holoscan/messages/camera_info_source_op.hpp>
#include <holoscan/messages/camera_info_yaml.hpp>
#include <holoscan/point_cloud/point_cloud_to_depth_op.hpp>
#include <holoscan/point_cloud/synthetic_scene.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "cloud_io.hpp"
#include "depth_image_report_op.hpp"
#include "point_cloud_sources.hpp"

namespace {

using std::chrono_literals::operator""ms;
namespace app = point_cloud_to_depth_app;
namespace hm = holoscan::messages;
namespace pc = holoscan::point_cloud;

constexpr std::string_view kAppName = "point_cloud_to_depth";

enum class Source { kSynthetic, kFiles };

struct Options {
  Source source{Source::kSynthetic};
  std::filesystem::path clouds;
  // Found by validate() for --source files: the .ply files in `clouds`, the
  // most points in one, and whether they have colors.
  std::vector<std::filesystem::path> cloud_files;
  std::uint64_t file_max_points{};
  bool loop{false};
  std::optional<std::uint32_t> count;
  std::uint32_t period_ms{33};
  // The synthetic camera's size; validate() sets it to the camera's for
  // --source files.
  bool size_given{false};
  int width{640};
  int height{480};
  pc::DepthFormat depth_format{pc::DepthFormat::kFloat32};
  std::optional<bool> color;
  // The synthetic source sends the camera info with every cloud.
  bool camera_info_per_frame{false};
  bool host_input{false};
  // The camera_info file for --source files, and the camera read from it by
  // validate().
  std::filesystem::path camera_info_file;
  std::optional<hm::CameraInfo> camera;
  std::optional<pc::Extrinsics> extrinsics;
  std::optional<float> depth_scale;
  float depth_min{0.1F};
  float depth_max{10.0F};
  int point_size{1};
  std::filesystem::path image_dir;
  // Synthetic clouds only; checked unless false.
  std::optional<bool> verify;
  std::uint32_t timeout_seconds{120};
  bool compile_only{false};
  bool help{false};
};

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

// Twelve comma-separated numbers: a 3x4 row-major [R | t].
pc::Extrinsics parse_extrinsics(std::string_view value, std::string_view option) {
  pc::Extrinsics result;
  std::size_t index = 0;
  while (true) {
    const std::size_t comma = value.find(',');
    if (index == 12) {
      throw std::invalid_argument(std::string(option) + " takes 12 comma-separated numbers");
    }
    result.matrix[index++] = parse_number<float>(value.substr(0, comma), option);
    if (comma == std::string_view::npos) {
      break;
    }
    value.remove_prefix(comma + 1);
  }
  if (index != 12) {
    throw std::invalid_argument(std::string(option) + " takes 12 comma-separated numbers");
  }
  return result;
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
      } else {
        throw std::invalid_argument("--source must be synthetic or files");
      }
    } else if (option == "--clouds") {
      opts.clouds = value;
    } else if (option == "--loop") {
      opts.loop = parse_bool(value, option);
    } else if (option == "--count") {
      opts.count = parse_number<std::uint32_t>(value, option);
    } else if (option == "--period-ms") {
      opts.period_ms = parse_number<std::uint32_t>(value, option);
    } else if (option == "--width") {
      opts.width = parse_number<int>(value, option);
      opts.size_given = true;
    } else if (option == "--height") {
      opts.height = parse_number<int>(value, option);
      opts.size_given = true;
    } else if (option == "--depth-format") {
      if (value == "float32") {
        opts.depth_format = pc::DepthFormat::kFloat32;
      } else if (value == "uint16") {
        opts.depth_format = pc::DepthFormat::kUint16;
      } else {
        throw std::invalid_argument("--depth-format must be float32 or uint16");
      }
    } else if (option == "--color") {
      opts.color = parse_bool(value, option);
    } else if (option == "--camera-info-per-frame") {
      opts.camera_info_per_frame = parse_bool(value, option);
    } else if (option == "--host-input") {
      opts.host_input = parse_bool(value, option);
    } else if (option == "--camera-info") {
      opts.camera_info_file = value;
    } else if (option == "--extrinsics") {
      opts.extrinsics = parse_extrinsics(value, option);
    } else if (option == "--depth-scale") {
      opts.depth_scale = parse_number<float>(value, option);
    } else if (option == "--depth-min") {
      opts.depth_min = parse_number<float>(value, option);
    } else if (option == "--depth-max") {
      opts.depth_max = parse_number<float>(value, option);
    } else if (option == "--point-size") {
      opts.point_size = parse_number<int>(value, option);
    } else if (option == "--image-dir") {
      opts.image_dir = value;
    } else if (option == "--verify") {
      opts.verify = parse_bool(value, option);
    } else if (option == "--timeout-seconds") {
      opts.timeout_seconds = parse_number<std::uint32_t>(value, option);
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
      << " [options]\n"
         "Input:\n"
         "  --source synthetic|files   A synthetic cloud with ground truth, or PLY files\n"
         "                             (default: synthetic)\n"
         "  --clouds DIR               Binary little-endian PLY files, read in name order\n"
         "  --loop true|false          Repeat the files until --count clouds (default: false)\n"
         "  --count N                  Clouds (default: 100 synthetic, every file once)\n"
         "  --period-ms N              Source period, 1..1000 ms (default: 33)\n"
         "Synthetic cloud:\n"
         "  --width N --height N       The camera's size, 64..4096 x 48..4096 (default: 640x480)\n"
         "  --camera-info-per-frame true|false\n"
         "                             Send the camera info with every cloud, its intrinsics\n"
         "                             changing, instead of from a camera_info file written\n"
         "                             at run time (default: false)\n"
         "  --host-input true|false    Send clouds in host instead of GPU memory\n"
         "                             (default: false)\n"
         "Projection:\n"
         "  --camera-info FILE         The camera's ROS camera_info YAML file, whose size the\n"
         "                             images have (--source files)\n"
         "  --extrinsics R00,R01,R02,TX,R10,R11,R12,TY,R20,R21,R22,TZ\n"
         "                             Row-major [R | t] from the files' frame into the camera\n"
         "                             optical frame (--source files; default: identity)\n"
         "  --depth-format float32|uint16\n"
         "                             float32 meters or uint16 counts (default: float32)\n"
         "  --depth-scale S            Meters per uint16 count (--source files; default: 0.001)\n"
         "  --depth-min M --depth-max M  Valid depth range in meters (default: 0.1, 10)\n"
         "  --point-size 1|3|5         Pixels a side each point covers (default: 1)\n"
         "  --color true|false         Also make a color image (default: true when the\n"
         "                             points have colors)\n"
         "Output:\n"
         "  --image-dir DIR            Write each depth image as DIR/depth_NNNNNN.pgm\n"
         "                             (millimeters) and color image as DIR/color_NNNNNN.ppm\n"
         "  --verify true|false        Check synthetic images against ground truth\n"
         "                             (default: true)\n"
         "  --compile-only true|false  Build and check the graph without running it\n"
         "  --timeout-seconds N        Fail when no image arrives for N seconds plus two\n"
         "                             source periods (default: 120); the first image\n"
         "                             gets 10 s more, for starting the session\n";
}

bool color_enabled(const Options& opts) { return opts.color.value_or(true); }

// The operator configurations a run uses; validate() checks them all before
// execute() builds the graph from them.
app::SyntheticCloudSourceConfig synthetic_source_config(const Options& opts) {
  return app::SyntheticCloudSourceConfig{
      .width = opts.width,
      .height = opts.height,
      .count = opts.count.value_or(0),
      .period = std::chrono::milliseconds(opts.period_ms),
      .millimeter_depth = opts.depth_format == pc::DepthFormat::kUint16,
      .color = color_enabled(opts),
      .camera_info = opts.camera_info_per_frame,
      .device_output = !opts.host_input,
      .delay_first_frame = !opts.camera_info_per_frame};
}

app::CloudFileSourceConfig file_source_config(const Options& opts) {
  return app::CloudFileSourceConfig{.files = opts.cloud_files,
                                    .max_points = opts.file_max_points,
                                    .color = color_enabled(opts),
                                    .count = opts.count.value_or(0),
                                    .loop = opts.loop,
                                    .period = std::chrono::milliseconds(opts.period_ms),
                                    .delay_first_frame = true};
}

std::uint32_t max_points(const Options& opts) {
  return opts.source == Source::kSynthetic
             ? pc::synthetic_cloud_layout(opts.width, opts.height).total()
             : static_cast<std::uint32_t>(
                   std::min<std::uint64_t>(opts.file_max_points, pc::kMaxPointsLimit));
}

pc::PointCloudToDepthConfig projection_config(const Options& opts) {
  return pc::PointCloudToDepthConfig{
      .max_width = opts.width,
      .max_height = opts.height,
      .extrinsics = opts.extrinsics,
      .depth_min = opts.depth_min,
      .depth_max = opts.depth_max,
      .depth_format = opts.depth_format,
      .depth_scale = opts.depth_scale.value_or(0.001F),
      .point_size = opts.point_size,
      .color = color_enabled(opts),
      .camera_info = {.timing = opts.camera_info_per_frame ? hm::CameraInfoTiming::kEveryFrame
                                                           : hm::CameraInfoTiming::kLatest},
      .max_points = max_points(opts)};
}

// A camera_info file of the synthetic camera, written for CameraInfoSourceOp
// to read, in a folder of its own that mkdtemp() names unpredictably, so that
// nothing can be planted where the file goes. Removed with this object, on
// every path out of the run.
class SyntheticCameraInfoFile {
 public:
  explicit SyntheticCameraInfoFile(const Options& opts) {
    std::string folder =
        (std::filesystem::temp_directory_path() / (std::string(kAppName) + "_XXXXXX")).string();
    if (::mkdtemp(folder.data()) == nullptr) {
      throw std::system_error(errno, std::generic_category(),
                              "cannot make a temporary folder for the camera_info file");
    }
    folder_ = folder;
    path_ = folder_ / "camera_info.yaml";
    try {
      hm::write_camera_info_yaml(
          pc::synthetic_camera_info(pc::synthetic_frame(opts.width, opts.height, 0, false)), path_);
    } catch (...) {
      remove();
      throw;
    }
  }
  ~SyntheticCameraInfoFile() { remove(); }
  SyntheticCameraInfoFile(const SyntheticCameraInfoFile&) = delete;
  SyntheticCameraInfoFile& operator=(const SyntheticCameraInfoFile&) = delete;

  [[nodiscard]] const std::filesystem::path& path() const { return path_; }

 private:
  void remove() noexcept {
    std::error_code ignored;
    std::filesystem::remove_all(folder_, ignored);
  }

  std::filesystem::path folder_;
  std::filesystem::path path_;
};

// Lists the files and reads their headers, so a missing folder or an
// unreadable file is a usage error rather than a failed run.
void inspect_files(Options& opts) {
  try {
    opts.cloud_files = app::list_ply_files(opts.clouds);
    std::optional<bool> colored;
    for (const auto& file : opts.cloud_files) {
      const app::PlyHeader header = app::read_ply_header(file);
      if (colored && *colored != header.color) {
        throw std::invalid_argument("either every PLY file has colors or none does; " +
                                    file.string() + " differs");
      }
      colored = header.color;
      opts.file_max_points = std::max(opts.file_max_points, header.points);
    }
    if (opts.color.value_or(false) && !*colored) {
      throw std::invalid_argument("--color true needs PLY files with colors");
    }
    if (!opts.color) {
      opts.color = *colored;
    }
  } catch (const std::runtime_error& error) {
    throw std::invalid_argument(error.what());
  }
  if (opts.file_max_points == 0) {
    throw std::invalid_argument(opts.clouds.string() + ": the PLY files have no points");
  }
  if (opts.file_max_points > pc::kMaxPointsLimit) {
    throw std::invalid_argument("a PLY file has more than " + std::to_string(pc::kMaxPointsLimit) +
                                " points");
  }
}

// Whether the 3x3 part of `transform` is a rotation: R^T R is the identity
// within float rounding and det(R) is positive, not a reflection's -1.
bool is_rotation(const pc::Extrinsics& transform) {
  const auto r = [&transform](int row, int col) {
    return static_cast<double>(transform.matrix[4 * row + col]);
  };
  constexpr double kTolerance = 1e-3;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      const double dot = r(0, i) * r(0, j) + r(1, i) * r(1, j) + r(2, i) * r(2, j);
      if (!(std::fabs(dot - (i == j ? 1.0 : 0.0)) <= kTolerance)) {
        return false;
      }
    }
  }
  const double det = r(0, 0) * (r(1, 1) * r(2, 2) - r(1, 2) * r(2, 1)) -
                     r(0, 1) * (r(1, 0) * r(2, 2) - r(1, 2) * r(2, 0)) +
                     r(0, 2) * (r(1, 0) * r(2, 1) - r(1, 1) * r(2, 0));
  return det > 0.0;
}

void validate(Options& opts) {
  if (opts.period_ms == 0 || opts.period_ms > 1000 || opts.timeout_seconds == 0) {
    throw std::invalid_argument("--period-ms must be 1..1000 and --timeout-seconds positive");
  }
  if (opts.source == Source::kFiles) {
    if (opts.clouds.empty()) {
      throw std::invalid_argument("--source files needs --clouds DIR");
    }
    if (opts.camera_info_file.empty()) {
      throw std::invalid_argument("--source files needs --camera-info FILE");
    }
    if (opts.camera_info_per_frame || opts.host_input || opts.size_given ||
        opts.verify.value_or(false)) {
      throw std::invalid_argument(
          "--camera-info-per-frame, --host-input, --width, --height and --verify apply to "
          "synthetic clouds; the images have the camera's size");
    }
    // The camera's size sizes the images; a file that cannot be read, or a
    // camera the operator cannot model (undistorted or rectified, without
    // skew), is a usage error.
    opts.camera = hm::read_camera_info_yaml(opts.camera_info_file);
    if (opts.camera->state == hm::CameraState::kRaw) {
      throw std::invalid_argument(opts.camera_info_file.string() +
                                  ": the camera describes raw images, with lens distortion; the "
                                  "operator models undistorted or rectified images only: "
                                  "undistort or rectify the images first");
    }
    if (opts.camera->skew != 0.0) {
      throw std::invalid_argument(opts.camera_info_file.string() +
                                  ": the camera has a skew; the operator models cameras without "
                                  "skew only");
    }
    opts.width = static_cast<int>(opts.camera->width);
    opts.height = static_cast<int>(opts.camera->height);
    inspect_files(opts);
    if (!opts.count) {
      opts.count = static_cast<std::uint32_t>(opts.cloud_files.size());
    }
    if (*opts.count == 0) {
      throw std::invalid_argument("--count must be positive");
    }
    app::validate_config(file_source_config(opts));
  } else {
    if (!opts.clouds.empty()) {
      throw std::invalid_argument("--clouds needs --source files");
    }
    if (opts.loop) {
      throw std::invalid_argument("--loop applies to --source files");
    }
    if (!opts.camera_info_file.empty() || opts.extrinsics) {
      throw std::invalid_argument(
          "the synthetic camera writes its own camera_info file and sets its own extrinsics; "
          "drop --camera-info and --extrinsics");
    }
    if (opts.depth_scale) {
      throw std::invalid_argument("synthetic uint16 depth is in millimeters; drop --depth-scale");
    }
    if (!opts.count) {
      opts.count = 100;
    }
    if (*opts.count == 0) {
      throw std::invalid_argument("--count must be positive");
    }
    app::validate_config(synthetic_source_config(opts));
    // The clouds are in the body frame; the operator moves them back.
    opts.extrinsics = pc::rigid_inverse(pc::synthetic_body_from_camera());
  }
  if (opts.depth_scale && opts.depth_format != pc::DepthFormat::kUint16) {
    throw std::invalid_argument("--depth-scale applies to --depth-format uint16");
  }
  if (!opts.image_dir.empty()) {
    std::error_code error;
    if (!std::filesystem::is_directory(opts.image_dir, error)) {
      throw std::invalid_argument("--image-dir is not a directory: " + opts.image_dir.string() +
                                  (error ? " (" + error.message() + ")" : ""));
    }
  }
  // The operator's own checks, such as the depth range.
  pc::validate_config(projection_config(opts));
  // The operator takes any finite [R | t]; the application promises a camera
  // pose, which a scale, a shear or a mirror is not.
  if (opts.source == Source::kFiles && opts.extrinsics && !is_rotation(*opts.extrinsics)) {
    throw std::invalid_argument(
        "--extrinsics must be a rigid transform: R must be a rotation (orthonormal, det(R) = +1)");
  }
}

using SignalDomain = holoscan::expected<holoscan::ManagedShutdownSignals, holoscan::Error>;

int execute(const Options& opts, SignalDomain& signals) {
  holoscan::Graph graph{std::string(kAppName)};
  const std::uint32_t frames = *opts.count;
  const bool color = color_enabled(opts);
  const holoscan::Output<hm::schema::PointCloudT>* cloud_out = nullptr;
  std::optional<holoscan::OperatorHandle<app::SyntheticCloudSourceOp>> synthetic;
  std::optional<holoscan::OperatorHandle<app::CloudFileSourceOp>> files;
  if (opts.source == Source::kSynthetic) {
    synthetic.emplace(
        graph.op<app::SyntheticCloudSourceOp>("source", synthetic_source_config(opts)));
    cloud_out = &(*synthetic)->point_cloud;
  } else {
    files.emplace(graph.op<app::CloudFileSourceOp>("source", file_source_config(opts)));
    cloud_out = &(*files)->point_cloud;
  }

  const pc::PointCloudToDepthConfig projection = projection_config(opts);
  auto project = graph.op<pc::PointCloudToDepthOp>("project", projection);
  auto report = std::make_shared<app::DepthReport>();
  std::optional<app::DepthImageTruth> truth;
  if (opts.source == Source::kSynthetic && opts.verify.value_or(true)) {
    truth = app::DepthImageTruth{
        .width = opts.width,
        .height = opts.height,
        .scene = pc::SceneTruth{.millimeter_depth = opts.depth_format == pc::DepthFormat::kUint16,
                                .format = projection.depth_format,
                                .depth_scale = projection.depth_scale,
                                .depth_min = projection.depth_min,
                                .depth_max = projection.depth_max,
                                .point_size = projection.point_size}};
  }
  auto reporter = graph.op<app::DepthImageReportOp>(
      "report", app::DepthImageReportConfig{.report = report,
                                            .expected_frames = frames,
                                            .depth_format = projection.depth_format,
                                            .depth_scale = projection.depth_scale,
                                            .color = color,
                                            .truth = truth,
                                            .image_dir = opts.image_dir});

  // Lossless edges: every image is checked, in order, against its frame. The
  // queue depth is the one each input declares in its operator's setup().
  const holoscan::ConnectionOptions lossless{.queue_policy = holoscan::QueuePolicy::kBlocking};
  graph.add_flow(*cloud_out, project->point_cloud, lossless);
  if (color) {
    graph.add_flow(project->color, reporter->color, lossless);
  }
  // The camera: with every synthetic cloud, or from a camera_info file, the
  // synthetic camera's written for this run. The file is read again when the
  // run starts, so it stays until the run is over.
  std::optional<SyntheticCameraInfoFile> synthetic_file;
  if (opts.camera_info_per_frame) {
    graph.add_flow((*synthetic)->camera_info, project->camera_info, lossless);
  } else {
    std::filesystem::path camera_info_file = opts.camera_info_file;
    if (opts.source == Source::kSynthetic) {
      camera_info_file = synthetic_file.emplace(opts).path();
    }
    auto camera = graph.op<hm::CameraInfoSourceOp>(
        "camera_info", hm::CameraInfoSourceConfig{.camera_info_path = camera_info_file});
    graph.add_flow(camera->camera_info, project->camera_info, hm::latest_camera_info_connection());
  }
  graph.add_flow(project->depth, reporter->depth, lossless);
  // One worker for the whole graph, as with a single source. With
  // CameraInfoSourceOp the graph has two sources, and the automatic
  // partitioning would give the frame source a worker of its own; it would
  // then run ahead of the projection and the reporter, which waits for each
  // image, and could find every slot of its output pool held.
  graph.partition(kAppName).include_all();
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));

  // GPU outputs are on device 0.
  holoscan::CompileOptions compile_options;
  const auto on_gpu = [&compile_options](std::string op, std::string port) {
    compile_options.deployment.bind_tensor_output_device(
        holoscan::TensorOutputDevicePlacement{.operator_path = std::move(op),
                                              .output_port = std::move(port),
                                              .device = holoscan::DeviceId{0}});
  };
  on_gpu("project", "depth");
  if (color) {
    on_gpu("project", "color");
  }
  if (opts.source == Source::kSynthetic && !opts.host_input) {
    on_gpu("source", "point_cloud");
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
    // The workers the graph runs on, one per partition.
    std::cout << kAppName << ": plan=OK workers=" << plan.execution_lanes().size() << '\n';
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
  auto session = signals ? holoscan::run_async(plan, *signals) : holoscan::run_async(plan);
  // The run times out when no image arrives for this long, however long it
  // takes in all: checking large images against the truth is slow, but it
  // goes on. Even 2^32 - 1 seconds fit the clock's nanoseconds, and the
  // period is at most 1000 ms (validate()), so the sum cannot overflow.
  const auto patience = std::chrono::steady_clock::duration(
      std::chrono::seconds(opts.timeout_seconds) + std::chrono::milliseconds(2 * opts.period_ms));
  // Until the first image, the wait also covers starting the session: loading
  // CUDA and the SDK and building the graph take up to about 3 s on a Jetson
  // Orin before the source sends anything. That is not a stall, so the first
  // image gets this much more time; every later one gets only `patience`.
  constexpr auto kStartupAllowance = std::chrono::seconds(10);
  std::uint32_t seen = 0;
  auto last_progress = std::chrono::steady_clock::now();
  bool timed_out = false;
  while (session.is_running()) {
    std::this_thread::sleep_for(10ms);
    const auto now = std::chrono::steady_clock::now();
    const auto allowed = seen == 0 ? patience + kStartupAllowance : patience;
    if (const std::uint32_t reported = report->frames.load(); reported != seen) {
      seen = reported;
      last_progress = now;
    } else if (now - last_progress >= allowed) {
      timed_out = true;
      break;
    }
  }
  if (timed_out) {
    std::cerr << kAppName << ": timed out: no image for " << opts.timeout_seconds << " s\n";
    session.request_stop();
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

  // A stop request (SIGINT, SIGTERM) ends the run early; that is not a
  // failure, but not a pass either.
  const bool stopped = !timed_out && termination == holoscan::RunTermination::kStopped;
  // Without a truth to check them against, images in which no point landed
  // most likely mean wrong intrinsics or extrinsics; they do not pass.
  const bool all_empty = !report->verified && report->frames != 0 && report->filled_pixels == 0;
  if (all_empty) {
    std::cerr << kAppName
              << ": warning: no point reached the image; check the intrinsics, the extrinsics "
                 "and the depth range\n";
  }
  // The clouds before the first camera info give no image; every one after
  // it, up to the last, must. Camera info sent with every cloud comes before
  // it; CameraInfoSourceOp sends when the run starts, a period before the
  // source's first cloud, so at most one cloud, should the worker run it
  // a period late, comes first. A run of one cloud relies on that period: should
  // its only cloud come first, it times out.
  const std::uint64_t before_camera_info = report->before_camera_info();
  const bool passed = !timed_out && session.diagnostics().empty() &&
                      termination == holoscan::RunTermination::kRequestedCompleted &&
                      report->complete(frames, opts.camera_info_per_frame ? 0U : 1U) && !all_empty;
  std::cout << std::fixed << std::setprecision(3) << kAppName
            << ": frames=" << report->frames.load() << '/' << frames
            << " before_camera_info=" << before_camera_info << " pixels=" << report->pixels
            << " filled=" << report->filled_pixels << " depth_m=[" << report->min_depth_m << ", "
            << report->max_depth_m << ']';
  if (!opts.image_dir.empty()) {
    std::cout << " files_written=" << report->files_written;
  }
  if (report->frame_gaps != 0) {
    std::cout << " frame_gaps=" << report->frame_gaps;
  }
  if (report->verified) {
    std::cout << " truth: wrong_depths=" << report->wrong_depths
              << " wrong_colors=" << report->wrong_colors << std::scientific << std::setprecision(2)
              << " max_error_m=" << report->max_error_m;
  }
  std::cout << '\n'
            << kAppName << ": verdict="
            << (passed    ? "PASS"
                : stopped ? "STOPPED"
                          : "FAIL")
            << '\n';
  return passed ? 0 : 1;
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
