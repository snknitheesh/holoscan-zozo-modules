// SPDX-FileCopyrightText: Copyright (c) 2026 zozo
// SPDX-License-Identifier: Apache-2.0
//
// How the demo connects its operators, in either of its two modes:
//
// - Lossless, for synthetic frames and image files: every frame is
//   segmented and reported, in order. A full queue holds back its producer;
//   the sources keep one frame in flight, so the segmenter, which cannot
//   send a refused output again, never meets one (see image_sources.hpp).
// - Real time, for the camera (and synthetic frames with --realtime true):
//   every edge keeps only the newest sample, and a full queue drops its
//   oldest. The segmenter never waits for, and is never refused by, a slower
//   consumer, and when the camera is faster than the segmenter, it takes the
//   newest frame. When the GPU falls behind and every output slot is still
//   held, the segmenter skips the image (drop_when_busy) and counts it.
//
// The display is real time in either mode.

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>

#include <holoscan/core/connection_options.hpp>

namespace sam3_app {

// Every sample, in order, at the queue depth its input declares in setup().
inline holoscan::ConnectionOptions lossless() {
  return {.queue_policy = holoscan::QueuePolicy::kBlocking};
}

// Only the newest sample: a consumer still busy finds the newest one waiting
// when it is done, and its producer is never held back.
inline holoscan::ConnectionOptions newest() {
  return {.queue_policy = holoscan::QueuePolicy::kDropOldest, .queue_depth = 1U};
}

// The default for the longest an image may take from its capture to its
// instances and still be paired with them (--pairing-latency-ms). SAM 3 with
// three FP16 prompts takes about 410 ms on a Jetson Orin (the module's
// README), the slowest platform measured; this leaves room for that. More
// prompts, FP32 engines or a slower power mode take longer and need more.
inline constexpr std::chrono::milliseconds kDefaultPairingLatency{600};

// The fastest source the pairing edges keep every frame of within the bound:
// 60 frames a second, the rate the demo assumes for a camera.
inline constexpr std::chrono::nanoseconds kFastestPairedPeriod{16'666'667};

// The longest --pairing-latency-ms: 240 frames of a 60 frame/s source.
inline constexpr std::chrono::milliseconds kMaxPairingLatency{4000};

// The frames a pairing edge keeps for a source with `period` between frames:
// those captured within `latency`, at least 4. A source faster than 60 frames
// a second keeps as many as one at 60 would, and at least 32, so it pairs only
// images whose instances come within that many of its periods; one further
// behind costs a skipped pair, not a stall.
inline std::uint32_t pairing_depth(std::chrono::nanoseconds period,
                                   std::chrono::nanoseconds latency) {
  const std::int64_t most = std::max<std::int64_t>(32, latency / kFastestPairedPeriod + 1);
  const std::int64_t periods =
      period > std::chrono::nanoseconds::zero() ? latency / period + 1 : most;
  return static_cast<std::uint32_t>(std::clamp<std::int64_t>(periods, 4, most));
}

// The newest frames, for a consumer that pairs a frame with its instances by
// capture time: the frame must still be queued when they arrive, a
// segmenter's latency later, and with one slot a faster source would already
// have replaced it.
inline holoscan::ConnectionOptions recent_frames(std::chrono::nanoseconds period,
                                                 std::chrono::nanoseconds latency) {
  return {.queue_policy = holoscan::QueuePolicy::kDropOldest,
          .queue_depth = pairing_depth(period, latency)};
}

}  // namespace sam3_app
