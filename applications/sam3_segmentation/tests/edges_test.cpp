// SPDX-FileCopyrightText: Copyright (c) 2026 zozo
// SPDX-License-Identifier: Apache-2.0
//
// The frames a pairing edge keeps (edges.hpp): every frame a source captures within the
// pairing bound, up to what a 60 frame/s source captures in it.

#include "edges.hpp"

#include <chrono>
#include <cstdint>
#include <iostream>

namespace {

int g_failures = 0;

void expect_depth(std::chrono::nanoseconds period, std::chrono::milliseconds latency,
                  std::uint32_t expected) {
  const std::uint32_t depth = sam3_app::pairing_depth(period, latency);
  if (depth != expected) {
    std::cerr << "pairing_depth(" << period.count() << " ns, " << latency.count()
              << " ms) = " << depth << ", expected " << expected << '\n';
    ++g_failures;
  }
}

}  // namespace

int main() {
  using std::chrono::milliseconds;
  using std::chrono::nanoseconds;
  const nanoseconds camera{16'666'667};
  // The default bound: the camera's frames of the last 600 ms.
  expect_depth(camera, milliseconds{600}, 36);
  // A longer bound keeps more of them: the camera pairs instances 2 s late.
  expect_depth(camera, milliseconds{2000}, 120);
  expect_depth(camera, milliseconds{4000}, 240);
  // A slower source keeps the frames of the bound, at least 4.
  expect_depth(milliseconds{50}, milliseconds{600}, 13);
  expect_depth(milliseconds{50}, milliseconds{2000}, 41);
  expect_depth(milliseconds{500}, milliseconds{600}, 4);
  // A faster one, what a 60 frame/s source would keep, and never fewer than 32.
  expect_depth(milliseconds{2}, milliseconds{600}, 36);
  expect_depth(milliseconds{2}, milliseconds{100}, 32);
  // No period known: as many as the bound allows.
  expect_depth(nanoseconds::zero(), milliseconds{2000}, 120);
  if (g_failures != 0) {
    return 1;
  }
  std::cout << "sam3_segmentation_edges: PASS\n";
  return 0;
}
