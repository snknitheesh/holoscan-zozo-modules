// SPDX-FileCopyrightText: Copyright (c) 2026 zozo
// SPDX-License-Identifier: Apache-2.0
//
// How the backends wait for the hardware: by polling, against a deadline, and stopping early when
// the caller's stop check asks. No CUDA or SDK: the host tests build this on its own.
// Module-private.

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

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
// Set, for the rest of the process, by the first wait that passes its deadline. The GPU may then
// never finish its work, and freeing memory (cudaFree waits for the whole device) would hang: the
// module gives its memory up instead (free_device() in backend.hpp).
inline std::atomic<bool> device_hung{false};

[[noreturn]] inline void throw_timeout(std::string_view what, std::chrono::milliseconds timeout) {
  device_hung = true;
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

// Runs calls that block without a deadline (a driver's own wait) on a thread of its own, so that
// the caller can wait for each one with a deadline and its stop check. A call the caller gave up
// on goes on running, and busy() stays true until it returns: until then, its owner must not free
// what the call uses. Destroying a busy caller leaves the thread to finish (or hang) on its own.
class BlockingCaller {
 public:
  BlockingCaller() : shared_(std::make_shared<Shared>()) {
    thread_ = std::thread([shared = shared_] { shared->serve(); });
  }
  ~BlockingCaller() {
    {
      const std::scoped_lock lock(shared_->mutex);
      shared_->quit = true;
    }
    shared_->wake.notify_all();
    if (busy()) {
      thread_.detach();  // Stuck in its call; it exits if the call ever returns.
    } else {
      thread_.join();
    }
  }
  BlockingCaller(const BlockingCaller&) = delete;
  BlockingCaller& operator=(const BlockingCaller&) = delete;

  // Runs `call` on the thread and waits for it, rethrowing what it threw. Throws DeviceTimeout
  // when it has not returned within `timeout`, WaitCancelled when the stop check asks first.
  // @throws std::logic_error when an earlier call is still running.
  void run(std::function<void()> call, std::chrono::milliseconds timeout, std::string_view what) {
    {
      const std::scoped_lock lock(shared_->mutex);
      if (shared_->call || shared_->running) {
        throw std::logic_error(std::string(what) + ": an earlier call has not returned");
      }
      shared_->call = std::move(call);
      shared_->done = false;
      shared_->error = nullptr;
    }
    shared_->wake.notify_all();
    const auto done = [this] {
      const std::scoped_lock lock(shared_->mutex);
      return shared_->done;
    };
    if (!poll_until(done, timeout, what, kSpinTime)) {
      throw_timeout(what, timeout);
    }
    const std::scoped_lock lock(shared_->mutex);
    if (shared_->error) {
      std::rethrow_exception(std::exchange(shared_->error, nullptr));
    }
  }

  // Whether a call is still running, or waiting to.
  [[nodiscard]] bool busy() const {
    const std::scoped_lock lock(shared_->mutex);
    return shared_->call != nullptr || shared_->running;
  }

  // Waits up to `timeout` for a call still running to return; true when none runs.
  bool settle(std::chrono::milliseconds timeout) const {
    const auto start = std::chrono::steady_clock::now();
    while (busy()) {
      if (std::chrono::steady_clock::now() - start >= timeout) return false;
      std::this_thread::sleep_for(std::chrono::microseconds{100});
    }
    return true;
  }

 private:
  struct Shared {
    std::mutex mutex;
    std::condition_variable wake;
    std::function<void()> call;
    bool running{};
    bool done{};
    bool quit{};
    std::exception_ptr error;

    void serve() {
      std::unique_lock lock(mutex);
      while (true) {
        wake.wait(lock, [this] { return quit || call != nullptr; });
        if (quit) {
          call = nullptr;  // Its owner is gone: a call not started yet does not run.
          return;
        }
        std::function<void()> next = std::exchange(call, nullptr);
        running = true;
        lock.unlock();
        std::exception_ptr thrown;
        try {
          next();
        } catch (...) {
          thrown = std::current_exception();
        }
        lock.lock();
        running = false;
        done = true;
        error = thrown;
      }
    }
  };
  std::shared_ptr<Shared> shared_;
  std::thread thread_;
};

}  // namespace holoscan::codec::detail
