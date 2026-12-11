// SPDX-FileCopyrightText: Copyright (c) 2026 zozo
// SPDX-License-Identifier: Apache-2.0
//
// The demo's --benchmark mode: VideoEncoder and VideoDecoder throughput, without a graph.

#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include <holoscan/codec/codec_types.hpp>

namespace codec_app {

struct BenchmarkOptions {
  // Frames timed per measurement.
  std::uint32_t frames{};
  // The backends to measure: a given one, or for kAuto the first that works here.
  holoscan::codec::Backend encoder_backend{holoscan::codec::Backend::kAuto};
  holoscan::codec::Backend decoder_backend{holoscan::codec::Backend::kAuto};
  // In CI, the backend the lane must run: then kAuto must pick it and the backend chosen, when it
  // is that one, must work; a run that would be skipped fails instead.
  std::optional<std::string> required;
};

// Encodes and decodes `frames` frames at 1920x1080 and 3840x2160 for each codec on the chosen
// backends, and prints frames per second. Returns 0, 1 when a measurement failed (or decoded
// fewer frames than it encoded, or in CI did not run the lane's backend), or 77 when the chosen
// backends do not encode and decode here (outside CI, or in CI a backend the lane does not run).
int run_benchmark(const BenchmarkOptions& options);

}  // namespace codec_app
