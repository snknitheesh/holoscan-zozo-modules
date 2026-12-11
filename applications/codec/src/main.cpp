// SPDX-FileCopyrightText: Copyright (c) 2026 zozo
// SPDX-License-Identifier: Apache-2.0
//
// Codec: hardware video encoding and decoding in a Holoscan graph. A synthetic camera's frames go
// through VideoEncoderOp and VideoDecoderOp; a reporter measures each decoded frame against the
// one sent (PSNR), the bitrate and the order, and HoloViz shows the original and the decoded
// frame side by side, in a window or offscreen.

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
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
#include <thread>
#include <utility>
#include <vector>

#include <holoscan/codec/video_codec.hpp>
#include <holoscan/codec/video_decoder_op.hpp>
#include <holoscan/codec/video_encoder_op.hpp>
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
#include <holoscan/visualization/holoviz_op.hpp>

#include "benchmark.hpp"
#include "report_op.hpp"
#include "test_source_op.hpp"

namespace {

using std::chrono_literals::operator""ms;
namespace app = codec_app;
namespace hc = holoscan::codec;
namespace viz = holoscan::visualization;

constexpr std::string_view kAppName = "codec_demo";

enum class Display { kAuto, kWindow, kOffscreen, kNone };

// The demo opts in to auto, so that it runs on every platform the module does.
hc::EncoderSettings default_settings() {
  hc::EncoderSettings settings;
  settings.backend = hc::Backend::kAuto;
  return settings;
}

struct Options {
  hc::EncoderSettings settings{default_settings()};
  hc::Backend decoder_backend{hc::Backend::kAuto};
  int width{1280};
  int height{720};
  std::optional<std::uint32_t> count;
  std::uint32_t period_ms{33};
  Display display{Display::kAuto};
  std::filesystem::path output;
  std::filesystem::path render_file;
  double min_psnr{0.0};
  std::uint32_t timeout_seconds{60};
  // Frames per measurement of the --benchmark mode; 0 runs the graph instead.
  std::uint32_t benchmark{0};
  bool compile_only{false};
  bool help{false};
  // The options given, in order.
  std::vector<std::string> given;
};

bool display_available() {
  const auto set = [](const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && *value != '\0';
  };
  return set("DISPLAY") || (set("WAYLAND_DISPLAY") && set("XDG_RUNTIME_DIR"));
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

template <typename T>
T parse_choice(std::optional<T> parsed, std::string_view option, const char* choices) {
  if (!parsed) {
    throw std::invalid_argument(std::string(option) + " must be " + choices);
  }
  return *parsed;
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
    opts.given.emplace_back(option);
    hc::EncoderSettings& s = opts.settings;
    if (option == "--codec") {
      s.codec = parse_choice(hc::parse_codec(value), option, "h264 or h265");
    } else if (option == "--backend") {
      s.backend = parse_choice(hc::parse_backend(value), option, "auto, nvcodec or v4l2");
      opts.decoder_backend = s.backend;
    } else if (option == "--rate-control") {
      s.rate_control = parse_choice(hc::parse_rate_control(value), option, "cbr, vbr or cqp");
    } else if (option == "--bitrate") {
      s.bitrate = parse_number<std::uint32_t>(value, option);
    } else if (option == "--qp") {
      s.qp = parse_number<int>(value, option);
    } else if (option == "--gop") {
      s.gop = parse_number<std::uint32_t>(value, option);
    } else if (option == "--preset") {
      s.preset = parse_choice(hc::parse_preset(value), option, "fast, medium or quality");
    } else if (option == "--low-latency") {
      if (value != "true" && value != "false") {
        throw std::invalid_argument("--low-latency requires true or false");
      }
      s.low_latency = value == "true";
    } else if (option == "--width") {
      opts.width = parse_number<int>(value, option);
    } else if (option == "--height") {
      opts.height = parse_number<int>(value, option);
    } else if (option == "--count") {
      opts.count = parse_number<std::uint32_t>(value, option);
    } else if (option == "--period-ms") {
      opts.period_ms = parse_number<std::uint32_t>(value, option);
    } else if (option == "--display") {
      if (value == "auto") {
        opts.display = Display::kAuto;
      } else if (value == "window") {
        opts.display = Display::kWindow;
      } else if (value == "offscreen") {
        opts.display = Display::kOffscreen;
      } else if (value == "none") {
        opts.display = Display::kNone;
      } else {
        throw std::invalid_argument("--display must be auto, window, offscreen or none");
      }
    } else if (option == "--output") {
      opts.output = value;
    } else if (option == "--render-file") {
      opts.render_file = value;
    } else if (option == "--min-psnr") {
      opts.min_psnr = parse_number<double>(value, option);
    } else if (option == "--benchmark") {
      opts.benchmark = parse_number<std::uint32_t>(value, option);
    } else if (option == "--timeout-seconds") {
      opts.timeout_seconds = parse_number<std::uint32_t>(value, option);
    } else if (option == "--compile-only") {
      if (value != "true" && value != "false") {
        throw std::invalid_argument("--compile-only requires true or false");
      }
      opts.compile_only = value == "true";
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
         "Encoding:\n"
         "  --codec h264|h265          (default: h264)\n"
         "  --backend auto|nvcodec|v4l2\n"
         "                             The hardware path (default: auto, the first that works;\n"
         "                             the module's own default is nvcodec)\n"
         "  --rate-control cbr|vbr|cqp (default: vbr)\n"
         "  --bitrate BPS              For cbr and vbr (default: 8000000)\n"
         "  --qp N                     For cqp, 0 (best) to 51 (default: 23)\n"
         "  --gop N                    Frames from one keyframe to the next (default: 30)\n"
         "  --preset fast|medium|quality (default: fast)\n"
         "  --low-latency true|false   (default: true)\n"
         "  --output FILE              Also write the raw stream (.h264 / .h265) here\n"
         "Frames:\n"
         "  --width N --height N       Synthetic frame size (default: 1280x720)\n"
         "  --count N                  Frames, then stop (default: until the window closes or\n"
         "                             Ctrl+C with a window; 60 without)\n"
         "  --period-ms N              Frame period, 1..1000 ms (default: 33)\n"
         "Display and checks:\n"
         "  --display auto|window|offscreen|none\n"
         "                             The original and the decoded frame side by side, in a\n"
         "                             window or rendered offscreen and checked (default: auto, a\n"
         "                             window when there is a display, else none)\n"
         "  --render-file FILE         Offscreen: write the last rendered frame here (PPM)\n"
         "  --min-psnr DB              Fail on a decoded frame below this PSNR (default: 0, off)\n"
         "  --timeout-seconds N        Fail when no frame comes for N seconds (default: 60)\n"
         "Graph:\n"
         "  --compile-only true|false  Build and check the graph, print its workers, and exit\n"
         "Benchmark:\n"
         "  --benchmark N              Instead of the graph, time N frames of encoding and\n"
         "                             decoding at 1080p and 2160p for each codec on --backend,\n"
         "                             and print frames per second; takes no other option\n";
}

void validate(Options& opts) {
  hc::validate_settings(opts.settings);
  if (opts.period_ms == 0 || opts.period_ms > 1000 || opts.timeout_seconds == 0) {
    throw std::invalid_argument("--period-ms must be 1..1000 and --timeout-seconds positive");
  }
  if (opts.width < hc::kMinFrameSide || opts.height < hc::kMinFrameSide || opts.width > 4096 ||
      opts.height > 4096) {
    throw std::invalid_argument("--width and --height must be 160 to 4096");
  }
  if (opts.display == Display::kAuto) {
    opts.display = display_available() ? Display::kWindow : Display::kNone;
  }
  if (opts.display == Display::kWindow && !display_available() && !opts.compile_only) {
    throw std::invalid_argument(
        "a window needs a display server; set DISPLAY or use --display "
        "offscreen or none");
  }
  if (!opts.render_file.empty() && opts.display != Display::kOffscreen) {
    throw std::invalid_argument("--render-file needs --display offscreen");
  }
  if (!opts.count && opts.display != Display::kWindow) {
    opts.count = 60;
  }
  if (opts.count && *opts.count == 0) {
    throw std::invalid_argument("--count must be positive");
  }
  // NaN or a negative bound would pass every frame, silently turning the check off.
  if (!std::isfinite(opts.min_psnr) || opts.min_psnr < 0.0) {
    throw std::invalid_argument("--min-psnr must be a number of dB, 0 or more");
  }
}

// The benchmark sets its own sizes, codecs and rates: it takes only --backend.
void validate_benchmark(const Options& opts) {
  for (const std::string& option : opts.given) {
    if (option != "--benchmark" && option != "--backend") {
      throw std::invalid_argument("--benchmark takes only --backend, not " + option);
    }
  }
}

// What the encoder will run on, for the labels: the configured backend, or the one auto picks.
std::string encoder_backend(const hc::EncoderSettings& settings) {
  std::string reasons;
  for (const hc::BackendStatus& status : hc::probe_encoder_backends(settings.codec)) {
    if (settings.backend != hc::Backend::kAuto && status.backend != settings.backend) {
      continue;
    }
    if (status.available) {
      return std::string(hc::backend_name(status.backend));
    }
    reasons += std::string(hc::backend_name(status.backend)) + ": " + status.detail + "; ";
  }
  throw std::runtime_error("no encoder for " + std::string(hc::codec_name(settings.codec)) +
                           " here: " + reasons);
}

// Frames the source may have out at once: it skips a tick while this many are not yet reported,
// so that no queue after it fills, in a finite run or in real time. A decoder without low latency
// holds frames back, up to the 16 a stream may keep for reordering, which must not stall it.
constexpr std::uint32_t kInFlight = 4;
constexpr std::uint32_t kInFlightReordering = 20;

// Every sample, in order. The source's pacing keeps these queues from filling.
holoscan::ConnectionOptions lossless(std::uint32_t in_flight) {
  return {.queue_policy = holoscan::QueuePolicy::kBlocking, .queue_depth = in_flight + 4U};
}

// Only the newest sample.
holoscan::ConnectionOptions newest() {
  return {.queue_policy = holoscan::QueuePolicy::kDropOldest, .queue_depth = 1U};
}

// The newest few: HoloViz shows the newest original no newer than the decoded frame, which is up
// to `in_flight` frames behind the source, so this edge keeps that many and a few more.
holoscan::ConnectionOptions recent(std::uint32_t in_flight) {
  return {.queue_policy = holoscan::QueuePolicy::kDropOldest, .queue_depth = in_flight + 4U};
}

using SignalDomain = holoscan::expected<holoscan::ManagedShutdownSignals, holoscan::Error>;

// The exit status that tells CTest a test was skipped.
constexpr int kSkipped = 77;

// How long a run that timed out may take to stop before the process exits without it.
constexpr std::chrono::seconds kStopGrace{10};

// In CI (HOLOSCAN_CI_PLATFORM set), the backend the lane must run: nvcodec on x86_64 and on
// Jetson Thor (compute capability 10 or later), v4l2 on Jetson Orin. Empty elsewhere.
std::optional<std::string> ci_backend() {
  const char* platform = std::getenv("HOLOSCAN_CI_PLATFORM");
  if (platform == nullptr || *platform == '\0') {
    return std::nullopt;
  }
  int device = 0;
  cudaDeviceProp properties{};
  const bool orin =
      std::string_view(platform) == "jetson" && cudaGetDevice(&device) == cudaSuccess &&
      cudaGetDeviceProperties(&properties, device) == cudaSuccess && properties.major < 10;
  return std::string(hc::backend_name(orin ? hc::Backend::kV4l2 : hc::Backend::kNvcodec));
}

int execute(const Options& opts, SignalDomain& signals) {
  // --compile-only touches no hardware: the operators choose their backend when they start.
  std::string backend = "none";
  const std::optional<std::string> required = opts.compile_only ? std::nullopt : ci_backend();
  if (!opts.compile_only) {
    try {
      backend = encoder_backend(opts.settings);
    } catch (const std::runtime_error& error) {
      if (required) {
        // A CI runner that lost its encoder fails rather than reports a skip.
        std::cout << kAppName << ": FAIL: HOLOSCAN_CI_PLATFORM is set, but " << error.what()
                  << '\n';
        return 1;
      }
      std::cout << kAppName << ": SKIPPED: " << error.what() << '\n';
      return kSkipped;
    }
  }
  if (required && opts.settings.backend == hc::Backend::kAuto && backend != *required) {
    std::cout << kAppName << ": FAIL: auto picked " << backend << ", but this CI lane runs "
              << *required << '\n';
    return 1;
  }
  // A finite run checks every frame and ends the stream after the last, so that a decoder without
  // low latency hands out the frames it still holds; an endless one (0) runs in real time.
  const std::uint32_t frames = opts.count.value_or(0);
  const std::uint32_t in_flight = opts.settings.low_latency ? kInFlight : kInFlightReordering;
  auto report = std::make_shared<app::CodecReport>();
  const bool render = opts.display != Display::kNone;

  holoscan::Graph graph{std::string(kAppName)};
  auto source = graph.op<app::TestSourceOp>(
      "source", app::TestSourceConfig{.width = opts.width,
                                      .height = opts.height,
                                      .count = frames,
                                      .period = std::chrono::milliseconds(opts.period_ms),
                                      .done = std::shared_ptr<const std::atomic<std::uint32_t>>(
                                          report, &report->frames),
                                      .in_flight = in_flight});
  auto encoder =
      graph.op<hc::VideoEncoderOp>("encoder", hc::VideoEncoderConfig{.settings = opts.settings,
                                                                     .max_width = opts.width,
                                                                     .max_height = opts.height,
                                                                     .output_path = opts.output,
                                                                     .frames_per_stream = frames});
  auto decoder = graph.op<hc::VideoDecoderOp>(
      "decoder", hc::VideoDecoderConfig{.backend = opts.decoder_backend,
                                        .output_format = hc::PixelFormat::kRgb8,
                                        .max_width = opts.width,
                                        .max_height = opts.height,
                                        .low_latency = opts.settings.low_latency});
  auto reporter =
      graph.op<app::CodecReportOp>("report", app::CodecReportConfig{.report = report,
                                                                    .width = opts.width,
                                                                    .height = opts.height,
                                                                    .codec = opts.settings.codec,
                                                                    .backend = backend,
                                                                    .expected_frames = frames,
                                                                    .min_psnr = opts.min_psnr,
                                                                    .lossless = true,
                                                                    .text = render});
  // Lossless from the source to the report, in real time too: every access unit is needed to
  // decode the next, and a frame the report never sees would hold the source back for good. In
  // real time the source skips a tick instead while the chain is behind (on a slow decoder, for
  // example), so no queue fills and no emit is refused.
  graph.add_flow(source->image, encoder->image, lossless(in_flight));
  graph.add_flow(encoder->bitstream, decoder->bitstream, lossless(in_flight));
  graph.add_flow(encoder->bitstream, reporter->bitstream, lossless(in_flight));
  graph.add_flow(decoder->image, reporter->decoded, lossless(in_flight));

  if (render) {
    const auto width = static_cast<std::uint32_t>(opts.width);
    const auto height = static_cast<std::uint32_t>(opts.height);
    viz::LayerStack layers;
    // The decoded frame drives each render; it goes on the right half, the original on the left.
    layers.add_image_layer("decoded", viz::ImageLayerDesc{.format = viz::ImageFormat::kR8G8B8Unorm,
                                                          .max_width = width,
                                                          .max_height = height,
                                                          .view = viz::ViewTransform{
                                                              .offset_x = 0.5F, .scale_x = 0.5F}});
    layers.add_image_layer("original",
                           viz::ImageLayerDesc{.format = viz::ImageFormat::kR8G8B8Unorm,
                                               .max_width = width,
                                               .max_height = height,
                                               .view = viz::ViewTransform{.scale_x = 0.5F}});
    layers.add_text_layer("stats",
                          viz::TextLayerDesc{.max_glyphs = 512, .normalized_coordinates = true});
    const auto max_input_age =
        std::max(8 * std::chrono::milliseconds(opts.period_ms), std::chrono::milliseconds{500});
    viz::SinkDesc sink = viz::WindowSinkDesc{
        .title = "Codec: original | decoded", .width = 2 * width, .height = height};
    if (opts.display == Display::kOffscreen) {
      sink = viz::CudaSinkDesc{
          .width = 2 * width, .height = height, .format = viz::ImageFormat::kR8G8B8A8Unorm};
    }
    auto visualizer = graph.op<viz::HolovizOp>(
        "holoviz", std::move(layers), std::move(sink),
        viz::HolovizOpOptions{.trigger = viz::LayerTrigger{0}, .max_input_age = max_input_age});
    graph.add_flow(decoder->image, visualizer->image_layer_input(0), newest());
    // HoloViz shows the newest original no newer than the decoded frame: keep a few, so that the
    // decoded frame's own original is still there when it arrives.
    graph.add_flow(source->image, visualizer->image_layer_input(1), recent(in_flight));
    graph.add_flow(reporter->stats, visualizer->tensor_layer_input(2), newest());
    if (opts.display == Display::kOffscreen) {
      auto checker = graph.op<app::RenderCheckOp>(
          "render_check", app::RenderCheckConfig{.report = report,
                                                 .width = opts.width,
                                                 .height = opts.height,
                                                 .min_psnr = std::max(opts.min_psnr - 3.0, 20.0),
                                                 .in_flight = in_flight,
                                                 .image_file = opts.render_file});
      graph.add_flow(visualizer->output(), checker->rendered, newest());
    }
  }
  // Every operator on one worker, in every mode: with a worker per operator a producer can run
  // while its consumer's lossless queue is full and fail on the refused emit, and HoloViz would
  // pair a decoded frame with whichever original was newest when its own worker ran.
  graph.partition(std::string(kAppName)).include_all();
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));

  // GPU outputs are on device 0.
  holoscan::CompileOptions compile_options;
  const auto on_gpu = [&compile_options](std::string op, std::string port) {
    compile_options.deployment.bind_tensor_output_device(
        holoscan::TensorOutputDevicePlacement{.operator_path = std::move(op),
                                              .output_port = std::move(port),
                                              .device = holoscan::DeviceId{0}});
  };
  on_gpu("source", "image");
  on_gpu("decoder", "image");
  if (opts.display == Display::kOffscreen) {
    on_gpu("holoviz", "output");
  }
  const auto plan = holoscan::compile(graph, std::move(compile_options));
  if (!plan.diagnostics().empty()) {
    std::cerr << holoscan::format_diagnostics(plan.diagnostics(), plan.graph()) << '\n';
  }
  if (!plan.ok()) {
    return 1;
  }
  if (opts.compile_only) {
    // The workers the graph runs on, one per partition with operators.
    std::cout << kAppName << ": plan=OK workers=" << plan.scheduler_plan().worker_count << '\n';
    return 0;
  }
  auto session = signals ? holoscan::run_async(plan, *signals) : holoscan::run_async(plan);
  // The run fails when no frame comes for this long; the first one also waits for the sessions.
  const auto patience = std::chrono::steady_clock::duration(
      std::chrono::seconds(opts.timeout_seconds) + 2 * std::chrono::milliseconds(opts.period_ms));
  std::uint32_t seen = 0;
  auto last_progress = std::chrono::steady_clock::now();
  bool timed_out = false;
  while (session.is_running()) {
    std::this_thread::sleep_for(10ms);
    const auto now = std::chrono::steady_clock::now();
    if (const std::uint32_t reported = report->frames.load(); reported != seen) {
      seen = reported;
      last_progress = now;
    } else if (now - last_progress >= patience) {
      timed_out = true;
      break;
    }
  }
  if (timed_out) {
    std::cerr << kAppName << ": timed out: no frame for " << opts.timeout_seconds << " s\n";
    session.request_stop();
    // The codec's waits end when the run stops; anything still blocked after this (a driver call
    // without a deadline) would hang the process, so it exits instead.
    if (!session.wait_for(kStopGrace)) {
      std::cout << kAppName << ": verdict=FAIL: the run did not stop within "
                << std::chrono::duration_cast<std::chrono::seconds>(kStopGrace).count()
                << " s of the timeout; a video engine may be hung" << std::endl;
      std::_Exit(1);
    }
  }
  session.wait();
  const holoscan::RunTermination termination = session.termination();
  const bool sdk_reported = termination == holoscan::RunTermination::kFailed &&
                            holoscan::automatic_diagnostic_logging_enabled() &&
                            holoscan::log_level() <= holoscan::LogLevel::ERROR;
  if (!session.diagnostics().empty() && !sdk_reported) {
    std::cerr << holoscan::format_diagnostics(session.diagnostics(), plan.graph()) << '\n';
  }
  if (signals) {
    (void)signals->close();
  }

  const std::scoped_lock lock(report->mutex);
  const std::uint32_t done = report->frames.load();
  for (const std::string& failure : report->failures) {
    std::cerr << kAppName << ": " << failure << '\n';
  }
  const bool stopped = !timed_out && termination == holoscan::RunTermination::kStopped;
  // Every rendered frame shows both halves right (see RenderCheckOp).
  const bool rendered_ok = opts.display != Display::kOffscreen ||
                           (report->rendered > 0 && report->rendered_matched == report->rendered);
  const bool passed = !timed_out && session.diagnostics().empty() &&
                      termination == holoscan::RunTermination::kRequestedCompleted &&
                      done == frames && report->failures.empty() && rendered_ok;
  // At the frame rate the encoder plans for, whatever the source's period.
  const double seconds =
      static_cast<double>(std::max<std::uint32_t>(done, 1U)) / opts.settings.frame_rate;
  std::cout << std::fixed << std::setprecision(2) << kAppName
            << ": codec=" << hc::codec_name(opts.settings.codec) << " backend=" << backend
            << " workers=" << plan.scheduler_plan().worker_count << " frames=" << done;
  if (frames != 0) std::cout << '/' << frames;
  std::cout << " keyframes=" << report->keyframes;
  if (done != 0) {
    std::cout << " psnr_db: mean=" << report->psnr_sum / done << " min=" << report->psnr_min
              << " bitrate_mbps=" << static_cast<double>(report->bytes) * 8.0 / seconds / 1e6;
  }
  if (opts.display == Display::kOffscreen) {
    std::cout << " rendered=" << report->rendered
              << " rendered_matched=" << report->rendered_matched;
  }
  std::cout << '\n'
            << kAppName << ": verdict="
            << (passed    ? "PASS"
                : stopped ? "STOPPED"
                          : "FAIL")
            << '\n';
  return passed || (stopped && frames == 0) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  // Before any other thread starts, so that the SDK can take over SIGINT and SIGTERM.
  SignalDomain signals = holoscan::ManagedShutdownSignals::create();
  Options opts;
  try {
    opts = parse_args(argc, argv);
    if (opts.help) {
      usage(argv[0]);
      return 0;
    }
    if (opts.benchmark == 0) {
      validate(opts);
    } else {
      validate_benchmark(opts);
    }
  } catch (const std::exception& error) {
    std::cerr << kAppName << ": " << error.what() << "\n(--help lists the options)\n";
    return 2;
  }
  try {
    if (opts.benchmark != 0) {
      return app::run_benchmark(app::BenchmarkOptions{.frames = opts.benchmark,
                                                      .encoder_backend = opts.settings.backend,
                                                      .decoder_backend = opts.decoder_backend,
                                                      .required = ci_backend()});
    }
    return execute(opts, signals);
  } catch (const std::exception& error) {
    std::cerr << kAppName << ": " << error.what() << '\n';
    return 1;
  }
}
