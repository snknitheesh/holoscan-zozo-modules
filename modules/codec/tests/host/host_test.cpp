// SPDX-FileCopyrightText: Copyright (c) 2026 zozo
// SPDX-License-Identifier: Apache-2.0
//
// The SDK-free parts: the Annex-B reader on hand-made H.264 and H.265 streams, the settings'
// names and validation, the test video and PSNR, and how the backends wait for the hardware.

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include <holoscan/codec/bitstream.hpp>
#include <holoscan/codec/codec_types.hpp>
#include <holoscan/codec/test_video.hpp>

#include "test_support.hpp"
#include "v4l2_pacing.hpp"
#include "wait.hpp"

namespace holoscan::codec {
namespace {

using Bytes = std::vector<std::uint8_t>;

// A NAL unit with a start code of `start_code` bytes, its header byte(s) and a payload.
void append_nal(Bytes& stream, Codec codec, int type, std::size_t start_code = 4,
                std::size_t payload = 6) {
  if (start_code == 4) stream.push_back(0);
  stream.insert(stream.end(), {0, 0, 1});
  if (codec == Codec::kH264) {
    stream.push_back(static_cast<std::uint8_t>(0x60 | type));  // nal_ref_idc 3
  } else {
    stream.push_back(static_cast<std::uint8_t>(type << 1));
    stream.push_back(1);  // nuh_temporal_id_plus1
  }
  for (std::size_t i = 0; i < payload; ++i) stream.push_back(static_cast<std::uint8_t>(0x80 + i));
}

void check_h264() {
  Bytes idr;
  append_nal(idr, Codec::kH264, 7);     // SPS
  append_nal(idr, Codec::kH264, 8, 3);  // PPS, three-byte start code
  append_nal(idr, Codec::kH264, 5);     // IDR slice
  const auto units = split_nal_units(Codec::kH264, idr);
  VERIFY(units.size() == 3);
  VERIFY(units[0].type == 7 && units[1].type == 8 && units[2].type == 5);
  VERIFY(units[0].offset == 4 && units[0].size == 7);
  VERIFY(units[1].offset == 4 + 7 + 3);
  const AccessUnitInfo info = analyze_access_unit(Codec::kH264, idr);
  VERIFY(info.sps && info.pps && info.idr && info.random_access && info.slices == 1);
  VERIFY(is_keyframe(Codec::kH264, idr));
  const Bytes sets = parameter_sets(Codec::kH264, idr);
  VERIFY(split_nal_units(Codec::kH264, sets).size() == 2);
  VERIFY(sets.size() == 2 * (4 + 7));

  Bytes p_frame;
  append_nal(p_frame, Codec::kH264, 1);
  VERIFY(!is_keyframe(Codec::kH264, p_frame));
  VERIFY(analyze_access_unit(Codec::kH264, p_frame).slices == 1);
  VERIFY(parameter_sets(Codec::kH264, p_frame).empty());
  // An IDR without its parameter sets cannot start decoding.
  Bytes bare_idr;
  append_nal(bare_idr, Codec::kH264, 5);
  VERIFY(analyze_access_unit(Codec::kH264, bare_idr).idr);
  VERIFY(!is_keyframe(Codec::kH264, bare_idr));
}

// An SEI NAL unit (H.264 type 6) holding `messages`, each {payloadType, payloadSize}, the payload
// bytes zero, then the rbsp trailing bits.
Bytes sei(std::initializer_list<std::pair<int, int>> messages) {
  Bytes nal = {0, 0, 0, 1, 0x06};
  for (const auto& [type, size] : messages) {
    for (int left = type; left >= 0xFF; left -= 0xFF) nal.push_back(0xFF);
    nal.push_back(static_cast<std::uint8_t>(type % 0xFF));
    nal.push_back(static_cast<std::uint8_t>(size));
    // Zero payload bytes, with emulation prevention after every second zero.
    int zeros = 0;
    for (int i = 0; i < size; ++i) {
      if (zeros == 2) {
        nal.push_back(3);
        zeros = 0;
      }
      nal.push_back(0);
      ++zeros;
    }
  }
  nal.push_back(0x80);
  return nal;
}

// A stream without IDRs (intra refresh, an open GOP) can start at a picture with a recovery point
// SEI message and its parameter sets.
void check_h264_recovery_point() {
  const auto access_unit = [](const Bytes& message, bool with_sets) {
    Bytes au;
    if (with_sets) {
      append_nal(au, Codec::kH264, 7);
      append_nal(au, Codec::kH264, 8);
    }
    au.insert(au.end(), message.begin(), message.end());
    append_nal(au, Codec::kH264, 1);  // A non-IDR slice.
    return au;
  };
  // A user-data message (type 5, 20 bytes with emulation prevention), then the recovery point.
  const Bytes refresh = access_unit(sei({{5, 20}, {6, 2}}), true);
  const AccessUnitInfo info = analyze_access_unit(Codec::kH264, refresh);
  VERIFY(info.recovery_point && info.random_access && !info.idr && info.slices == 1);
  VERIFY(is_keyframe(Codec::kH264, refresh));
  // Without its parameter sets it cannot start decoding.
  VERIFY(!is_keyframe(Codec::kH264, access_unit(sei({{6, 2}}), false)));
  // Other messages are no recovery point, nor is a type whose 0xFF prefix sums past 6.
  const Bytes other = access_unit(sei({{5, 20}, {4, 3}}), true);
  VERIFY(!analyze_access_unit(Codec::kH264, other).recovery_point);
  VERIFY(!is_keyframe(Codec::kH264, other));
  VERIFY(
      !analyze_access_unit(Codec::kH264, access_unit(sei({{0xFF + 6, 1}}), true)).recovery_point);
  // A truncated message is not read past its end.
  Bytes truncated = {0, 0, 0, 1, 0x06, 0xFF, 0xFF};
  VERIFY(!analyze_access_unit(Codec::kH264, truncated).recovery_point);
}

void check_h265() {
  Bytes idr;
  append_nal(idr, Codec::kH265, 32);  // VPS
  append_nal(idr, Codec::kH265, 33);  // SPS
  append_nal(idr, Codec::kH265, 34);  // PPS
  append_nal(idr, Codec::kH265, 19);  // IDR_W_RADL
  const AccessUnitInfo info = analyze_access_unit(Codec::kH265, idr);
  VERIFY(info.vps && info.sps && info.pps && info.idr && info.random_access);
  VERIFY(info.nal_units == 4 && info.slices == 1);
  VERIFY(is_keyframe(Codec::kH265, idr));
  VERIFY(split_nal_units(Codec::kH265, parameter_sets(Codec::kH265, idr)).size() == 3);
  // Without the VPS, not a keyframe for H.265.
  Bytes no_vps;
  append_nal(no_vps, Codec::kH265, 33);
  append_nal(no_vps, Codec::kH265, 34);
  append_nal(no_vps, Codec::kH265, 20);
  VERIFY(!is_keyframe(Codec::kH265, no_vps));
  // A CRA is a random access point, not an IDR.
  Bytes cra;
  append_nal(cra, Codec::kH265, 21);
  VERIFY(analyze_access_unit(Codec::kH265, cra).random_access);
  VERIFY(!analyze_access_unit(Codec::kH265, cra).idr);
  Bytes trail;
  append_nal(trail, Codec::kH265, 1);
  VERIFY(!analyze_access_unit(Codec::kH265, trail).random_access);
  VERIFY(!analyze_access_unit(Codec::kH265, cra).bla &&
         !analyze_access_unit(Codec::kH265, cra).rasl);
  // BLA and RASL pictures.
  for (const int type : {16, 17, 18}) {
    Bytes bla;
    append_nal(bla, Codec::kH265, type);
    VERIFY(analyze_access_unit(Codec::kH265, bla).bla);
  }
  for (const int type : {8, 9}) {
    Bytes rasl;
    append_nal(rasl, Codec::kH265, type);
    VERIFY(analyze_access_unit(Codec::kH265, rasl).rasl);
  }
  VERIFY(!analyze_access_unit(Codec::kH265, trail).rasl);
  Bytes end = trail;
  append_nal(end, Codec::kH265, 36);  // End of sequence.
  VERIFY(analyze_access_unit(Codec::kH265, end).end_of_sequence);
  VERIFY(!analyze_access_unit(Codec::kH265, trail).end_of_sequence);
}

void check_degenerate_streams() {
  VERIFY(split_nal_units(Codec::kH264, {}).empty());
  const Bytes no_start = {1, 2, 3, 4, 5};
  VERIFY(split_nal_units(Codec::kH264, no_start).empty());
  VERIFY(!is_keyframe(Codec::kH264, no_start));
  const Bytes only_start = {0, 0, 0, 1};
  VERIFY(split_nal_units(Codec::kH264, only_start).empty());
  // Leading garbage is skipped; trailing zeros before the next start code are not payload.
  Bytes stream = {7, 7};
  append_nal(stream, Codec::kH264, 7, 3, 2);
  stream.insert(stream.end(), {0, 0});
  append_nal(stream, Codec::kH264, 8, 3, 2);
  const auto units = split_nal_units(Codec::kH264, stream);
  VERIFY(units.size() == 2);
  VERIFY(units[0].offset == 5 && units[0].size == 3);
}

void check_settings() {
  for (const Codec codec : {Codec::kH264, Codec::kH265}) {
    VERIFY(parse_codec(codec_name(codec)) == codec);
  }
  VERIFY(parse_codec("hevc") == Codec::kH265 && parse_codec("avc") == Codec::kH264);
  VERIFY(!parse_codec("vp9"));
  for (const Backend backend : {Backend::kNvcodec, Backend::kV4l2, Backend::kAuto}) {
    VERIFY(parse_backend(backend_name(backend)) == backend);
  }
  // An explicit backend by default; auto is opt-in.
  VERIFY(EncoderSettings{}.backend == Backend::kNvcodec);
  for (const RateControl rc : {RateControl::kCbr, RateControl::kVbr, RateControl::kConstQp}) {
    VERIFY(parse_rate_control(rate_control_name(rc)) == rc);
  }
  for (const Preset preset : {Preset::kFast, Preset::kMedium, Preset::kQuality}) {
    VERIFY(parse_preset(preset_name(preset)) == preset);
  }
  for (const PixelFormat format : {PixelFormat::kRgb8, PixelFormat::kBgr8, PixelFormat::kRgba8,
                                   PixelFormat::kBgra8, PixelFormat::kNv12}) {
    VERIFY(parse_pixel_format(pixel_format_name(format)) == format);
  }
  VERIFY(bytes_per_pixel(PixelFormat::kRgba8) == 4 && bytes_per_pixel(PixelFormat::kNv12) == 0);

  validate_settings(EncoderSettings{});
  const auto rejects = [](EncoderSettings settings) {
    return test::throws<std::invalid_argument>([&] { validate_settings(settings); });
  };
  EncoderSettings s;
  s.gop = 0;
  VERIFY(rejects(s));
  s = {};
  s.bitrate = 1000;
  VERIFY(rejects(s));
  s = {};
  s.rate_control = RateControl::kVbr;
  s.max_bitrate = s.bitrate - 1;
  VERIFY(rejects(s));
  s = {};
  s.rate_control = RateControl::kConstQp;
  s.qp = -1;
  VERIFY(rejects(s));
  s.qp = 51;
  validate_settings(s);
  s.bitrate = 0;  // Unused with a constant QP.
  validate_settings(s);
  s = {};
  s.frame_rate = 0.5;
  VERIFY(rejects(s));
  s.frame_rate = std::nan("");
  VERIFY(rejects(s));
}

void check_test_video() {
  const auto a = render_test_frame(320, 240, 7);
  const auto b = render_test_frame(320, 240, 7);
  const auto next = render_test_frame(320, 240, 8);
  VERIFY(a.size() == 320U * 240U * 3U);
  VERIFY(a == b);
  VERIFY(a != next);
  VERIFY(std::isinf(psnr(a, b, 320, 240, 3)));
  const double moved = psnr(a, next, 320, 240, 3);
  VERIFY(moved > 5.0 && moved < 30.0);
  // One pixel off by one: MSE 1/(320*240*3).
  Bytes c = a;
  c[0] = static_cast<std::uint8_t>(c[0] ^ 1);
  const double expected = 10.0 * std::log10(255.0 * 255.0 * 320 * 240 * 3);
  VERIFY(std::abs(psnr(a, c, 320, 240, 3) - expected) < 1e-9);
  const auto rgba = render_test_frame(33, 17, 3, 4);
  VERIFY(rgba.size() == 33U * 17U * 4U && rgba[3] == 255);
  VERIFY(test::throws<std::invalid_argument>([] { (void)render_test_frame(0, 10, 0); }));
  VERIFY(test::throws<std::invalid_argument>([&] { (void)psnr(a, b, 321, 240, 3); }));
}

// poll_until: true once ready, false at the deadline, WaitCancelled when the stop check asks.
void check_poll_until() {
  using std::chrono_literals::operator""ms;
  int polls = 0;
  VERIFY(detail::poll_until([&] { return ++polls == 3; }, 1000ms, "polling"));
  VERIFY(!detail::poll_until([] { return false; }, 5ms, "polling"));
  const StopCheck stop = [] { return true; };
  const detail::StopScope scope(stop);
  VERIFY(test::throws<WaitCancelled>(
      [] { (void)detail::poll_until([] { return false; }, 1000ms, "polling"); }));
  VERIFY(detail::poll_until([] { return true; }, 1000ms, "polling"));  // Ready: no check.
}

// BlockingCaller: a call's result and exception come back; one that blocks past the deadline is a
// DeviceTimeout, and the caller stays busy until it returns.
void check_blocking_caller() {
  using std::chrono_literals::operator""ms;
  detail::BlockingCaller caller;
  int value = 0;
  caller.run([&] { value = 7; }, 1000ms, "a call");
  VERIFY(value == 7 && !caller.busy());
  VERIFY(test::throws<std::invalid_argument>(
      [&] { caller.run([] { throw std::invalid_argument("bad"); }, 1000ms, "a call"); }));

  std::mutex mutex;
  std::condition_variable released;
  bool release = false;
  const auto blocked = [&] {
    std::unique_lock lock(mutex);
    released.wait(lock, [&] { return release; });
  };
  VERIFY(test::throws<DeviceTimeout>([&] { caller.run(blocked, 20ms, "a stuck call"); }));
  VERIFY(caller.busy() && !caller.settle(5ms));
  VERIFY(test::throws<std::logic_error>([&] { caller.run([] {}, 20ms, "a second call"); }));
  {
    const std::scoped_lock lock(mutex);
    release = true;
  }
  released.notify_all();
  VERIFY(caller.settle(1000ms));
  caller.run([&] { value = 8; }, 1000ms, "a call after");
  VERIFY(value == 8);

  const StopCheck stop = [] { return true; };
  const detail::StopScope scope(stop);
  VERIFY(test::throws<WaitCancelled>(
      [&] { caller.run([] { std::this_thread::sleep_for(50ms); }, 1000ms, "a call"); }));
  VERIFY(caller.settle(1000ms));
}

// BlockingCaller: a call its caller gave up on before it started does not run once the caller is
// gone: what it uses may be gone too.
void check_abandoned_call() {
  const auto ran = std::make_shared<std::atomic<int>>(0);
  const StopCheck stopped = [] { return true; };
  for (int attempt = 0; attempt < 2000; ++attempt) {
    detail::BlockingCaller caller;
    const detail::StopScope scope(stopped);
    try {
      caller.run([ran] { ++*ran; }, std::chrono::seconds{1}, "abandoned call");
    } catch (const WaitCancelled&) {
      // Given up on: the call may have started, or still be queued.
    }
  }
  std::this_thread::sleep_for(std::chrono::milliseconds{100});
  // A call that had started (or even returned) before its caller went runs; one still queued
  // must not, and of 2000 some were still queued.
  VERIFY_MSG(*ran < 2000, "all 2000 abandoned calls ran");
}

// The v4l2 decoder's low-latency pacing: it stops waiting after one slow frame, and waits again
// once the decoder has caught up; one slow frame makes one access unit late, not all that follow.
void check_low_latency_pacing() {
  detail::LowLatencyPacing pacing;
  // Keeping up: each access unit's frame comes within the wait.
  VERIFY(pacing.wait_for(0, true, false, 0));
  VERIFY(pacing.wait_for(1, true, true, 0));
  VERIFY(pacing.wait_for(2, true, true, 1));
  // Access unit 2's frame is slow: the wait times out.
  pacing.timed_out();
  VERIFY(pacing.behind() && pacing.late() == 1);
  // By access unit 3, frame 2 came out: caught up, so it waits again.
  VERIFY(pacing.wait_for(3, true, true, 2));
  VERIFY(!pacing.behind());
  for (std::uint64_t id = 4; id < 100; ++id) {
    VERIFY(pacing.wait_for(id, true, true, id - 1));
  }
  VERIFY(pacing.late() == 1 && pacing.falls() == 1);

  // Still behind at the next access unit (frame 101 not out yet): it does not wait, and that
  // access unit's frame comes late too, until the frames catch up.
  VERIFY(pacing.wait_for(100, true, true, 99));
  pacing.timed_out();  // Access unit 100's frame is slow.
  VERIFY(!pacing.wait_for(101, true, true, 99));
  VERIFY(!pacing.wait_for(102, true, true, 100));
  VERIFY(pacing.wait_for(103, true, true, 102));
  VERIFY(pacing.late() == 4 && pacing.falls() == 2);

  // Parameter sets alone (access unit 104, then 106) give no frame: not waited for, never late,
  // and the decoder has caught up once the frame before them is out.
  VERIFY(!pacing.wait_for(104, false, true, 103));
  VERIFY(pacing.late() == 4);
  VERIFY(pacing.wait_for(105, true, true, 103));
  pacing.timed_out();  // Access unit 105's frame is slow.
  VERIFY(!pacing.wait_for(106, false, true, 104));
  VERIFY(pacing.wait_for(107, true, true, 105));
  VERIFY(pacing.late() == 5 && pacing.falls() == 3);
}

}  // namespace
}  // namespace holoscan::codec

int main() {
  using namespace holoscan::codec;  // NOLINT(build/namespaces)
  return test::run({
      {"H.264 access units", check_h264},
      {"H.264 recovery points", check_h264_recovery_point},
      {"H.265 access units", check_h265},
      {"degenerate streams", check_degenerate_streams},
      {"settings", check_settings},
      {"test video and PSNR", check_test_video},
      {"polling with a deadline", check_poll_until},
      {"blocking calls with a deadline", check_blocking_caller},
      {"an abandoned call does not run", check_abandoned_call},
      {"v4l2 low-latency pacing", check_low_latency_pacing},
  });
}
