// SPDX-FileCopyrightText: Copyright (c) 2026 zozo
// SPDX-License-Identifier: Apache-2.0
//
// How the backends wait for the hardware: by polling, against a deadline, and stopping early when
// the caller's stop check asks. No CUDA or SDK: the host tests build this on its own.
// Module-private.

#pragma once

#include <chrono>
#include <string>
#include <string_view>
#include <thread>

#include <holoscan/codec/codec_types.hpp>

namespace holoscan::codec::detail {

// The longest the hardware may take for one frame, or a CUDA stream it shares for one frame's
// work, before the engine is taken to be hung.
inline constexpr std::chrono::milliseconds kEngineTimeout{5000};
// How long a wait for one frame's hardware work yields rather than sleeps: most finish within it.
inline constexpr std::chrono::milliseconds kSpinTime{2};

// The stop check of the encoder or decoder call running on this thread, or null.
inline thread_local const StopCheck* active_stop_check = nullptr;

// Makes `check` the stop check of the waits on this thread for a scope.
class StopScope {
 public:
  explicit StopScope(const StopCheck& check) : previous_(active_stop_check) {
    active_stop_check = check ? &check : nullptr;
  }
  ~StopScope() { active_stop_check = previous_; }
  StopScope(const StopScope&) = delete;
  StopScope& operator=(const StopScope&) = delete;

 private:
  const StopCheck* previous_;
};

// Throws WaitCancelled when the stop check on this thread asks to stop.
inline void throw_if_stopped(std::string_view what) {
  if (active_stop_check != nullptr && (*active_stop_check)()) {
    throw WaitCancelled(std::string(what) + ": stopped while waiting");
  }
}

// DeviceTimeout for `what`, which did not finish within `timeout`.
[[noreturn]] inline void throw_timeout(std::string_view what, std::chrono::milliseconds timeout) {
  throw DeviceTimeout(std::string(what) + ": no response within " +
                      std::to_string(timeout.count()) +
                      " ms; the video engine may be hung (rebooting the system, on a Jetson the "
                      "board, resets it)");
}

// Polls `ready` until it is true (returns true) or `timeout` passes (returns ready() then),
// yielding for the first `spin` and then sleeping in short steps. Throws WaitCancelled when the
// stop check on this thread asks to stop; `what` names the wait.
template <typename Ready>
bool poll_until(Ready&& ready, std::chrono::nanoseconds timeout, std::string_view what,
                std::chrono::nanoseconds spin = {}) {
  constexpr std::chrono::microseconds kPollInterval{100};
  const auto start = std::chrono::steady_clock::now();
  while (!ready()) {
    const auto waited = std::chrono::steady_clock::now() - start;
    if (waited >= timeout) {
      return ready();
    }
    throw_if_stopped(what);
    if (waited < spin) {
      std::this_thread::yield();
    } else {
      std::this_thread::sleep_for(kPollInterval);
    }
  }
  return true;
}

}  // namespace holoscan::codec::detail
