// SPDX-FileCopyrightText: Copyright (c) 2026 zozo
// SPDX-License-Identifier: Apache-2.0
//
// When the v4l2 decoder, with low latency, waits for each access unit's own frame. No V4L2, CUDA
// or SDK: the host tests build this on its own. Module-private.

#pragma once

#include <cstdint>

namespace holoscan::codec::detail {

// With low latency, decode() waits for the frame of the access unit it was given, which follows
// within a few milliseconds while the decoder keeps up. When one frame takes longer than that
// wait, the decoder is behind: decode() stops waiting, and hands frames out as they come, one or
// more access units late, until the decoder has caught up, when every frame before the next
// access unit's is out; then it waits again. An access unit that gives no frame (parameter sets
// alone) is not waited for, and is never late.
class LowLatencyPacing {
 public:
  // Before access unit `id` (ids count up in decode order): whether decode() waits for its
  // frame, given whether it gives one, whether any frame has come out, and the access unit of the
  // latest one.
  [[nodiscard]] bool wait_for(std::uint64_t id, bool gives_frame, bool shown,
                              std::uint64_t last_shown) {
    if (!gives_frame) {
      return false;
    }
    // Caught up: the frame of the access unit before this one (that gives one) is out.
    if (behind_ && shown && (!framed_ || last_shown >= previous_)) {
      behind_ = false;
    }
    framed_ = true;
    previous_ = id;
    if (behind_) {
      ++late_;
    }
    return !behind_;
  }

  // The wait for an access unit's frame timed out: its frame comes late.
  void timed_out() {
    behind_ = true;
    ++late_;
    ++falls_;
  }

  [[nodiscard]] bool behind() const noexcept { return behind_; }
  // Access units whose frame came out of a later decode() than their own.
  [[nodiscard]] std::uint64_t late() const noexcept { return late_; }
  // Times the decoder fell behind.
  [[nodiscard]] std::uint64_t falls() const noexcept { return falls_; }

 private:
  bool behind_{};
  // The latest access unit that gave a frame, if any.
  bool framed_{};
  std::uint64_t previous_{};
  std::uint64_t late_{};
  std::uint64_t falls_{};
};

}  // namespace holoscan::codec::detail
