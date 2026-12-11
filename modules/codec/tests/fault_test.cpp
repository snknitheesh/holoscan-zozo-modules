// SPDX-FileCopyrightText: Copyright (c) 2026 zozo
// SPDX-License-Identifier: Apache-2.0
//
// VideoEncoder, VideoDecoder and their operators over fake backends that fail on demand, as a
// hung video engine would: a wait that times out is a DeviceTimeout, after which the session is
// dropped and the next frame starts a new one; a wait gives up when the caller's stop check asks;
// the operators report a timeout as ErrorCode::kTimeout and a stopping run as no failure. With
// the argument `hung`, nvcodec's engine hangs from the start: its start-up check reports it
// unavailable within seconds, saying why, and auto picks v4l2. The fakes replace the hardware
// backends at link time (this binary builds the module's front end from its sources, without
// them); they need a GPU only for the color conversion. Also the encoder's image reader on
// tensors the SDK's operator test harness will not carry: other element types, and strides that
// step back.

#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <holoscan/codec/video_codec.hpp>
#include <holoscan/codec/video_decoder_op.hpp>
#include <holoscan/codec/video_encoder_op.hpp>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/testing/operator_test_harness.hpp>

#include "backend.hpp"
#include "image_input.hpp"
#include "test_support.hpp"
#include "wait.hpp"

namespace holoscan::codec {

// A hung GPU, for this binary's code (the module's sources are built into it): while
// hung_gpu().hung is set, no stream finishes for cudaStreamQuery, and a wait of this binary's
// code that cannot be bounded (cudaStreamSynchronize, or a copy into pageable host memory, which
// returns only once it is done) is counted, as is a cudaFree, which waits for the whole device.
struct HungGpu {
  std::atomic<bool> hung{false};
  std::atomic<int> unbounded_waits{0};
  std::atomic<int> frees{0};
};
HungGpu& hung_gpu() {
  static HungGpu instance;
  return instance;
}

namespace {

using std::chrono_literals::operator""ms;
using Bytes = std::vector<std::uint8_t>;

// What a fake backend does with a frame.
enum class Behavior {
  kWorks,
  // Its wait for the hardware times out at once: a DeviceTimeout.
  kTimesOut,
  // Waits 30 s for the hardware, as a hung engine with the real deadline would; stoppable.
  kWaitsLong,
};

struct Fakes {
  std::atomic<Behavior> encode{Behavior::kWorks};
  std::atomic<Behavior> decode{Behavior::kWorks};
  std::atomic<int> encoders{0};
  std::atomic<int> decoders{0};
  // nvcodec's engine never answers, as after a wedge; a v4l2 backend exists and works.
  std::atomic<bool> nvcodec_hung{false};
  std::atomic<bool> v4l2{false};
  // The fake encoder reports its session stuck, and records the frame memory it was given.
  std::atomic<bool> stuck{false};
  std::atomic<const std::uint8_t*> frame{nullptr};
  // Each access unit the fake decoder decodes counts as damaged, and as late.
  std::atomic<bool> damage{false};
  // The fake decoder does not say which access unit a frame came from (as v4l2 without low
  // latency), and gives no frame for an access unit without a slice.
  std::atomic<bool> inexact{false};
  // Whether the front end said the latest access unit gives a frame.
  std::atomic<bool> gives_frame{true};
  // Whether the fake decoder keeps the first access unit's frame and hands it out with the next
  // one's, as a reordering decoder does; and whether the GPU then hangs, once both are out.
  std::atomic<bool> hold_back{false};
  std::atomic<bool> hang_after_two{false};
};
Fakes& fakes() {
  static Fakes instance;
  return instance;
}

// An H.264 access unit that reads as a keyframe (SPS, PPS, IDR slice), and one that does not.
const Bytes kKeyframe{0, 0, 0, 1, 0x67, 0x42, 0, 0, 0, 1, 0x68, 0xce, 0, 0, 0, 1, 0x65, 0x88};
const Bytes kInterframe{0, 0, 0, 1, 0x41, 0x9a};
// Parameter sets alone (SPS, PPS): no slice, so no frame.
const Bytes kParameterSets{0, 0, 0, 1, 0x67, 0x42, 0, 0, 0, 1, 0x68, 0xce};
// H.265: a CRA picture with its parameter sets (VPS, SPS, PPS), a RASL picture, and a trailing one.
const Bytes kCra = [] {
  Bytes unit{0, 0, 0, 1, 0x40, 0x01, 0, 0, 0, 1, 0x42, 0x01};              // VPS, SPS
  const Bytes rest{0, 0, 0, 1, 0x44, 0x01, 0, 0, 0, 1, 0x2a, 0x01, 0xaf};  // PPS, CRA
  unit.insert(unit.end(), rest.begin(), rest.end());
  return unit;
}();
const Bytes kRasl{0, 0, 0, 1, 0x10, 0x01, 0xaf};
const Bytes kTrail{0, 0, 0, 1, 0x02, 0x01, 0xaf};
// A trailing picture that ends its sequence (an end of sequence NAL unit after it).
const Bytes kTrailThenEnd{0, 0, 0, 1, 0x02, 0x01, 0xaf, 0, 0, 0, 1, 0x48, 0x01};

void behave(Behavior behavior, const char* what) {
  if (behavior == Behavior::kTimesOut) {
    if (!detail::poll_until([] { return false; }, 1ms, what)) {
      detail::throw_timeout(what, 1ms);
    }
  } else if (behavior == Behavior::kWaitsLong) {
    if (!detail::poll_until([] { return false; }, std::chrono::seconds{30}, what)) {
      detail::throw_timeout(what, std::chrono::seconds{30});
    }
  }
}

class FakeEncoder final : public detail::EncoderBackend {
 public:
  explicit FakeEncoder(Backend backend) : backend_(backend) { ++fakes().encoders; }
  std::vector<std::uint8_t> encode(const detail::Nv12Frame& frame, bool keyframe,
                                   cudaStream_t /*stream*/) override {
    fakes().frame = frame.luma;
    if (backend_ == Backend::kNvcodec && fakes().nvcodec_hung) {
      std::this_thread::sleep_for(std::chrono::seconds{30});  // Not even stoppable.
    }
    behave(fakes().encode, "fake encoder");
    return keyframe ? kKeyframe : kInterframe;
  }
  [[nodiscard]] bool stuck() const noexcept override { return fakes().stuck; }

 private:
  Backend backend_;
};

class FakeDecoder final : public detail::DecoderBackend {
 public:
  FakeDecoder() {
    ++fakes().decoders;
    detail::check_cuda(cudaMallocPitch(&memory_, &pitch_, kSide, kSide * 3 / 2), "cudaMallocPitch");
    detail::check_cuda(cudaMemset(memory_, 128, pitch_ * kSide * 3 / 2), "cudaMemset");
  }
  ~FakeDecoder() override { cudaFree(memory_); }
  void decode(std::span<const std::uint8_t> access_unit, std::uint64_t id, bool gives_frame,
              cudaStream_t stream, const detail::FrameSink& sink) override {
    behave(fakes().decode, "fake decoder");
    fakes().gives_frame = gives_frame;
    // As a decoder does: no frame for parameter sets alone, nor for a RASL picture after the CRA
    // picture decoding started at.
    if (fakes().inexact && (std::ranges::equal(access_unit, kParameterSets) ||
                            std::ranges::equal(access_unit, kRasl))) {
      return;
    }
    if (fakes().damage) {
      ++damaged_;
      ++late_;
    }
    const auto* luma = static_cast<const std::uint8_t*>(memory_);
    const detail::Nv12Frame frame{.luma = luma,
                                  .luma_pitch = pitch_,
                                  .chroma = luma + pitch_ * kSide,
                                  .chroma_pitch = pitch_,
                                  .width = kSide,
                                  .height = kSide};
    if (fakes().hold_back && !kept_) {
      kept_ = id;
      return;
    }
    const bool two = kept_.has_value();
    if (kept_) sink(frame, *std::exchange(kept_, std::nullopt));
    sink(frame, id);
    detail::sync_stream(stream, "fake decoder");
    if (two && fakes().hang_after_two) hung_gpu().hung = true;
  }
  void flush(cudaStream_t /*stream*/, const detail::FrameSink& /*sink*/) override {}
  [[nodiscard]] bool exact_ids() const noexcept override { return !fakes().inexact; }
  [[nodiscard]] std::uint64_t damaged() const noexcept override { return damaged_; }
  [[nodiscard]] std::uint64_t late() const noexcept override { return late_; }

 private:
  static constexpr int kSide = 160;
  std::uint64_t damaged_{};
  std::uint64_t late_{};
  std::optional<std::uint64_t> kept_;
  void* memory_{};
  std::size_t pitch_{};
};

}  // namespace

template <typename Function>
Function next_cuda(const char* name) {
  return reinterpret_cast<Function>(dlsym(RTLD_NEXT, name));
}

// Whether `caller` is code of this binary (the module's), not of the SDK's libraries, which call
// these functions too.
bool from_here(void* caller) {
  Dl_info own{};
  Dl_info info{};
  return dladdr(reinterpret_cast<void*>(&hung_gpu), &own) != 0 && dladdr(caller, &info) != 0 &&
         own.dli_fbase == info.dli_fbase;
}

}  // namespace holoscan::codec

extern "C" cudaError_t cudaStreamQuery(cudaStream_t stream) {
  static const auto real =
      holoscan::codec::next_cuda<cudaError_t (*)(cudaStream_t)>("cudaStreamQuery");
  return holoscan::codec::hung_gpu().hung ? cudaErrorNotReady : real(stream);
}

extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  static const auto real =
      holoscan::codec::next_cuda<cudaError_t (*)(cudaStream_t)>("cudaStreamSynchronize");
  if (holoscan::codec::hung_gpu().hung && holoscan::codec::from_here(__builtin_return_address(0))) {
    ++holoscan::codec::hung_gpu().unbounded_waits;
  }
  return real(stream);
}

extern "C" cudaError_t cudaFree(void* memory) {
  static const auto real = holoscan::codec::next_cuda<cudaError_t (*)(void*)>("cudaFree");
  if (holoscan::codec::hung_gpu().hung && memory != nullptr &&
      holoscan::codec::from_here(__builtin_return_address(0))) {
    ++holoscan::codec::hung_gpu().frees;  // It would wait for the whole, hung, device.
  }
  return real(memory);
}

extern "C" cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count,
                                       cudaMemcpyKind kind, cudaStream_t stream) {
  using Copy = cudaError_t (*)(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
  static const auto real = holoscan::codec::next_cuda<Copy>("cudaMemcpyAsync");
  if (holoscan::codec::hung_gpu().hung && kind == cudaMemcpyDeviceToHost &&
      holoscan::codec::from_here(__builtin_return_address(0))) {
    cudaPointerAttributes attributes{};
    if (cudaPointerGetAttributes(&attributes, dst) == cudaSuccess &&
        attributes.type == cudaMemoryTypeUnregistered) {
      ++holoscan::codec::hung_gpu().unbounded_waits;
    }
  }
  return real(dst, src, count, kind, stream);
}

namespace holoscan::codec {

// The hardware backends, replaced: nvcodec is a fake, and so is v4l2 when it is present.
namespace detail {

Probe probe_nvcodec_encoder(Codec /*codec*/) { return {.available = true, .detail = "fake"}; }
Probe probe_nvcodec_decoder(Codec /*codec*/) { return {.available = true, .detail = "fake"}; }
std::unique_ptr<EncoderBackend> create_nvcodec_encoder(const EncoderSettings& /*settings*/,
                                                       int /*width*/, int /*height*/) {
  return std::make_unique<FakeEncoder>(Backend::kNvcodec);
}
std::unique_ptr<DecoderBackend> create_nvcodec_decoder(Codec /*codec*/, bool /*low_latency*/) {
  return std::make_unique<FakeDecoder>();
}
Probe probe_v4l2_encoder(Codec /*codec*/) {
  return {.available = fakes().v4l2, .detail = fakes().v4l2 ? "fake" : "missing"};
}
Probe probe_v4l2_decoder(Codec codec) { return probe_v4l2_encoder(codec); }
std::unique_ptr<EncoderBackend> create_v4l2_encoder(const EncoderSettings& /*settings*/,
                                                    int /*width*/, int /*height*/) {
  return std::make_unique<FakeEncoder>(Backend::kV4l2);
}
std::unique_ptr<DecoderBackend> create_v4l2_decoder(Codec /*codec*/, bool /*low_latency*/) {
  return std::make_unique<FakeDecoder>();
}

}  // namespace detail

namespace {

constexpr int kSide = 160;

// A gray kSide x kSide RGB8 image in device memory, freed with the returned holder.
struct GrayImage {
  GrayImage() {
    detail::check_cuda(cudaMalloc(&data, kSide * kSide * 3), "cudaMalloc");
    detail::check_cuda(cudaMemset(data, 128, kSide * kSide * 3), "cudaMemset");
  }
  ~GrayImage() { cudaFree(data); }
  GrayImage(const GrayImage&) = delete;
  GrayImage& operator=(const GrayImage&) = delete;
  [[nodiscard]] DeviceImage image() const {
    return DeviceImage{.data = static_cast<const std::uint8_t*>(data),
                       .pitch = kSide * 3,
                       .width = kSide,
                       .height = kSide};
  }
  void* data{};
};

EncoderSettings settings() {
  EncoderSettings result;
  result.backend = Backend::kNvcodec;
  return result;
}

void reset_fakes() {
  fakes().encode = Behavior::kWorks;
  fakes().decode = Behavior::kWorks;
  fakes().encoders = 0;
  fakes().decoders = 0;
  fakes().damage = false;
  fakes().inexact = false;
  fakes().stuck = false;
  fakes().hold_back = false;
  fakes().hang_after_two = false;
}

// A timeout is a DeviceTimeout, and drops the session: the next frame starts a new stream, with
// a keyframe numbered 0.
void check_encoder_timeout() {
  reset_fakes();
  const GrayImage gray;
  VideoEncoder encoder(settings());
  VERIFY(encoder.encode(gray.image(), 0, nullptr).index == 0);
  VERIFY(encoder.encode(gray.image(), 1, nullptr).index == 1);
  fakes().encode = Behavior::kTimesOut;
  VERIFY(test::throws<DeviceTimeout>([&] { (void)encoder.encode(gray.image(), 2, nullptr); }));
  fakes().encode = Behavior::kWorks;
  const EncodedFrame next = encoder.encode(gray.image(), 3, nullptr);
  VERIFY_MSG(fakes().encoders == 2, std::to_string(fakes().encoders) + " sessions");
  VERIFY(next.index == 0 && next.keyframe);
}

// A timeout is a DeviceTimeout, and drops the session: access units are skipped until the next
// keyframe starts a new one.
void check_decoder_timeout() {
  reset_fakes();
  VideoDecoder decoder(Codec::kH264, Backend::kNvcodec);
  VERIFY(decoder.decode(kKeyframe, 0, nullptr).size() == 1);
  fakes().decode = Behavior::kTimesOut;
  VERIFY(test::throws<DeviceTimeout>([&] { (void)decoder.decode(kInterframe, 1, nullptr); }));
  fakes().decode = Behavior::kWorks;
  VERIFY(decoder.decode(kInterframe, 2, nullptr).empty());
  VERIFY(decoder.skipped() == 1);
  VERIFY(decoder.decode(kKeyframe, 3, nullptr).size() == 1);
  VERIFY_MSG(fakes().decoders == 2, std::to_string(fakes().decoders) + " sessions");
}

// Whether `memory` is still an allocation of the CUDA runtime.
bool allocated(const void* memory) {
  cudaPointerAttributes attributes{};
  return cudaPointerGetAttributes(&attributes, memory) == cudaSuccess &&
         attributes.type == cudaMemoryTypeDevice;
}

// A session dropped while stuck keeps the frame it was given allocated, as the hardware may
// still read it; the next session gets a frame of its own. After one that is not stuck, the next
// session reuses the frame.
void check_stuck_session() {
  reset_fakes();
  const GrayImage gray;
  VideoEncoder encoder(settings());
  VERIFY(encoder.encode(gray.image(), 0, nullptr).index == 0);
  const std::uint8_t* const first = fakes().frame;
  fakes().encode = Behavior::kTimesOut;
  fakes().stuck = true;
  VERIFY(test::throws<DeviceTimeout>([&] { (void)encoder.encode(gray.image(), 1, nullptr); }));
  fakes().encode = Behavior::kWorks;
  fakes().stuck = false;
  VERIFY_MSG(allocated(first), "the stuck session's frame was freed");
  VERIFY(encoder.encode(gray.image(), 2, nullptr).index == 0);
  const std::uint8_t* const second = fakes().frame;
  VERIFY(second != first);
  detail::check_cuda(cudaFree(const_cast<std::uint8_t*>(first)), "cudaFree");  // The test's own.
  fakes().encode = Behavior::kTimesOut;
  VERIFY(test::throws<DeviceTimeout>([&] { (void)encoder.encode(gray.image(), 3, nullptr); }));
  fakes().encode = Behavior::kWorks;
  VERIFY(encoder.encode(gray.image(), 4, nullptr).index == 0);
  VERIFY_MSG(fakes().frame == second, "a session that was not stuck gave up its frame");
}

// The damaged and late frames a session counts stay counted after the session ends.
void check_counts_kept() {
  reset_fakes();
  fakes().damage = true;
  VideoDecoder decoder(Codec::kH264, Backend::kNvcodec);
  VERIFY(decoder.decode(kKeyframe, 0, nullptr).size() == 1);
  VERIFY(decoder.damaged() == 1 && decoder.late() == 1);
  VERIFY(decoder.flush(nullptr).empty());  // Ends the session.
  VERIFY(decoder.damaged() == 1 && decoder.late() == 1);
  VERIFY(decoder.decode(kKeyframe, 1, nullptr).size() == 1);
  VERIFY_MSG(
      decoder.damaged() == 2 && decoder.late() == 2,
      std::to_string(decoder.damaged()) + " damaged, " + std::to_string(decoder.late()) + " late");
}

// Where the decoder does not say which access unit a frame came from, an access unit of parameter
// sets alone, which gives no frame, does not leave its pts for the next frame to take.
void check_parameter_sets_alone() {
  reset_fakes();
  fakes().inexact = true;
  VideoDecoder decoder(Codec::kH264, Backend::kNvcodec);
  std::vector<DecodedFrame> frames = decoder.decode(kKeyframe, 10, nullptr);
  VERIFY(frames.size() == 1 && frames[0].pts == 10);
  VERIFY(decoder.decode(kParameterSets, 20, nullptr).empty());
  frames = decoder.decode(kInterframe, 30, nullptr);
  VERIFY(frames.size() == 1);
  VERIFY_MSG(frames[0].pts == 30 && frames[0].unit == 2,
             "pts " + std::to_string(frames[0].pts) + ", unit " + std::to_string(frames[0].unit));
  fakes().inexact = false;
}

// Where the decoder does not say which access unit a frame came from, a RASL picture after the CRA
// picture the stream starts at, which the decoder does not show, leaves no pts behind.
void check_rasl_after_cra() {
  reset_fakes();
  fakes().inexact = true;
  VideoDecoder decoder(Codec::kH265, Backend::kNvcodec);
  std::vector<DecodedFrame> frames = decoder.decode(kCra, 30, nullptr);
  VERIFY(frames.size() == 1 && frames[0].pts == 30);
  VERIFY(decoder.decode(kRasl, 10, nullptr).empty());
  VERIFY(!fakes().gives_frame);  // The backend is told not to wait for a frame.
  frames = decoder.decode(kTrail, 40, nullptr);
  VERIFY_MSG(frames.size() == 1 && frames[0].pts == 40,
             "pts " + std::to_string(frames.empty() ? -1 : frames[0].pts));
  VERIFY(fakes().gives_frame);
  // After an end of sequence, a CRA picture starts afresh: its RASL pictures are hidden too.
  VERIFY(decoder.decode(kTrailThenEnd, 50, nullptr).size() == 1);
  VERIFY(decoder.decode(kCra, 70, nullptr).size() == 1);
  VERIFY(decoder.decode(kRasl, 60, nullptr).empty());
  frames = decoder.decode(kTrail, 80, nullptr);
  VERIFY_MSG(frames.size() == 1 && frames[0].pts == 80,
             "pts " + std::to_string(frames.empty() ? -1 : frames[0].pts));
  fakes().inexact = false;
}

// A host tensor over `bytes` (which outlive it), with `shape`, `strides` in elements, and `dtype`.
std::shared_ptr<holoscan::Tensor> tensor_over(Bytes& bytes, std::vector<std::int64_t> shape,
                                              std::vector<std::int64_t> strides, DLDataType dtype) {
  struct Storage {
    DLManagedTensor managed{};
    std::vector<std::int64_t> shape;
    std::vector<std::int64_t> strides;
  };
  auto storage = std::make_unique<Storage>();
  storage->shape = std::move(shape);
  storage->strides = std::move(strides);
  storage->managed.dl_tensor = {.data = bytes.data(),
                                .device = {kDLCPU, 0},
                                .ndim = static_cast<std::int32_t>(storage->shape.size()),
                                .dtype = dtype,
                                .shape = storage->shape.data(),
                                .strides = storage->strides.data(),
                                .byte_offset = 0};
  storage->managed.manager_ctx = storage.get();
  storage->managed.deleter = [](DLManagedTensor* value) {
    delete static_cast<Storage*>(value->manager_ctx);
  };
  return std::make_shared<holoscan::Tensor>(&storage.release()->managed);
}

// The encoder's reader refuses elements other than uint8, and an NV12 tensor with an empty axis
// or a stride that steps back, whose planes would not lie after its first byte; it reads a
// well-formed one.
void check_image_reader() {
  constexpr std::int64_t kSide = 160;
  constexpr std::int64_t kBytes = kSide * kSide * 3 / 2;
  Bytes bytes(static_cast<std::size_t>(kBytes) * 2U);
  holoscan::schema::ImageT image;
  image.width = kSide;
  image.height = kSide;
  image.encoding = holoscan::schema::ImageEncoding_NV12;
  image.plane_layouts = {
      holoscan::schema::ImagePlaneLayout(0, kSide, kSide * kSide),
      holoscan::schema::ImagePlaneLayout(kSide * kSide, kSide, kSide * kSide / 2)};
  const DLDataType u8{kDLUInt, 8, 1};
  const auto reads = [&](std::shared_ptr<holoscan::Tensor> tensor) {
    image.data = std::move(tensor);
    const auto view = detail::view_image(image);
    return view ? std::string() : view.error();
  };
  VERIFY(reads(tensor_over(bytes, {kBytes}, {1}, u8)).empty());
  const std::string wide = reads(tensor_over(bytes, {kBytes / 2}, {1}, DLDataType{kDLUInt, 16, 1}));
  VERIFY_MSG(wide.find("uint8") != std::string::npos, wide);
  // Shapes whose extent, 1 + sum((shape - 1) * stride), is negative: wrapped, it looked huge, and
  // the planes seemed to fit.
  const std::string back = reads(tensor_over(bytes, {2, 1}, {-2, 1}, u8));
  VERIFY_MSG(back.find("positive strides") != std::string::npos, back);
  const std::string empty = reads(tensor_over(bytes, {0}, {2}, u8));
  VERIFY_MSG(empty.find("non-empty axes") != std::string::npos, empty);
}

// A wait gives up, with WaitCancelled, once the stop check asks; long before its deadline.
void check_stop_check() {
  reset_fakes();
  const GrayImage gray;
  VideoEncoder encoder(settings());
  fakes().encode = Behavior::kWaitsLong;
  const auto start = std::chrono::steady_clock::now();
  encoder.set_stop_check([start] { return std::chrono::steady_clock::now() - start > 50ms; });
  VERIFY(test::throws<WaitCancelled>([&] { (void)encoder.encode(gray.image(), 0, nullptr); }));
  VERIFY(std::chrono::steady_clock::now() - start < std::chrono::seconds{5});

  VideoDecoder decoder(Codec::kH264, Backend::kNvcodec);
  fakes().decode = Behavior::kWaitsLong;
  decoder.set_stop_check([] { return true; });
  VERIFY(test::throws<WaitCancelled>([&] { (void)decoder.decode(kKeyframe, 0, nullptr); }));
}

// A host tensor owning `bytes`, with `shape` (packed).
std::shared_ptr<holoscan::Tensor> host_tensor(Bytes bytes, std::vector<std::int64_t> shape) {
  struct Storage {
    DLManagedTensor managed{};
    std::vector<std::int64_t> shape;
    Bytes bytes;
  };
  auto storage = std::make_unique<Storage>();
  storage->shape = std::move(shape);
  storage->bytes = std::move(bytes);
  storage->managed.dl_tensor = {.data = storage->bytes.data(),
                                .device = {kDLCPU, 0},
                                .ndim = static_cast<std::int32_t>(storage->shape.size()),
                                .dtype = {kDLUInt, 8, 1},
                                .shape = storage->shape.data(),
                                .strides = nullptr,
                                .byte_offset = 0};
  storage->managed.manager_ctx = storage.get();
  storage->managed.deleter = [](DLManagedTensor* value) {
    delete static_cast<Storage*>(value->manager_ctx);
  };
  return std::make_shared<holoscan::Tensor>(&storage.release()->managed);
}

holoscan::schema::ImageT image_message() {
  holoscan::schema::ImageT image;
  image.width = kSide;
  image.height = kSide;
  image.encoding = holoscan::schema::ImageEncoding_RGB8;
  image.header = std::make_shared<holoscan::schema::HeaderT>();
  image.header->capture_timestamp_ns = 1'000'000'000;
  image.data = host_tensor(Bytes(kSide * kSide * 3, 128), {kSide, kSide, 3});
  return image;
}

schema::EncodedVideoFrameT unit_message() {
  schema::EncodedVideoFrameT unit;
  unit.header = std::make_shared<holoscan::schema::HeaderT>();
  unit.header->capture_timestamp_ns = 1'000'000'000;
  unit.codec = schema::VideoCodec_H264;
  unit.width = kSide;
  unit.height = kSide;
  unit.pts = 1'000'000'000;
  unit.keyframe = true;
  unit.data = host_tensor(kKeyframe, {static_cast<std::int64_t>(kKeyframe.size())});
  return unit;
}

VideoEncoderConfig encoder_config() {
  VideoEncoderConfig config;
  config.settings = settings();
  config.max_width = kSide;
  config.max_height = kSide;
  return config;
}

VideoDecoderConfig decoder_config() {
  return VideoDecoderConfig{.backend = Backend::kNvcodec, .max_width = kSide, .max_height = kSide};
}

// The operators fail the run with ErrorCode::kTimeout on a timeout.
void check_operator_timeouts() {
  reset_fakes();
  fakes().encode = Behavior::kTimesOut;
  auto encoder = holoscan::testing::create_operator_test<VideoEncoderOp>(encoder_config());
  encoder.push("image", image_message());
  encoder.capture_snapshot<schema::EncodedVideoFrameT>("bitstream");
  const auto encoded = encoder.run();
  VERIFY_MSG(!encoded.ok() && encoded.describe_failure().find("kTimeout") != std::string::npos,
             encoded.describe_failure());

  fakes().decode = Behavior::kTimesOut;
  auto decoder = holoscan::testing::create_operator_test<VideoDecoderOp>(decoder_config());
  decoder.push("bitstream", unit_message());
  decoder.output_device("image", holoscan::DeviceId{0});
  decoder.capture_snapshot<holoscan::schema::ImageT>("image");
  const auto decoded = decoder.run();
  VERIFY_MSG(!decoded.ok() && decoded.describe_failure().find("kTimeout") != std::string::npos,
             decoded.describe_failure());
}

// On a GPU that does not finish its work, the operators' own waits for their streams end at their
// deadline with kTimeout: none waits without one, and once one has timed out, no memory is freed
// (the encoder's staged image, at stop).
void check_operator_stream_waits() {
  reset_fakes();
  hung_gpu().unbounded_waits = 0;
  hung_gpu().frees = 0;
  auto encoder = holoscan::testing::create_operator_test<VideoEncoderOp>(encoder_config());
  encoder.push("image", image_message());  // In host memory: copied to the device first.
  encoder.capture_snapshot<schema::EncodedVideoFrameT>("bitstream");
  hung_gpu().hung = true;
  const auto encoded = encoder.run();
  hung_gpu().hung = false;
  VERIFY_MSG(!encoded.ok() && encoded.describe_failure().find("kTimeout") != std::string::npos,
             encoded.describe_failure());
  VERIFY_MSG(hung_gpu().unbounded_waits == 0,
             std::to_string(hung_gpu().unbounded_waits) + " waits without a deadline");
  VERIFY_MSG(hung_gpu().frees == 0, std::to_string(hung_gpu().frees) + " frees on a hung GPU");

  // A device image, converted into the encoder's own frame memory, whose encoding times out: that
  // memory is given up at stop, not freed.
  {
    hung_gpu().frees = 0;
    auto device_encoder = holoscan::testing::create_operator_test<VideoEncoderOp>(encoder_config());
    holoscan::schema::ImageT image = image_message();
    auto on_device = image.data->copy_to(DLDevice{kDLCUDA, 0});
    VERIFY(on_device && cudaDeviceSynchronize() == cudaSuccess);
    if (!on_device) return;
    image.data = std::make_shared<holoscan::Tensor>(std::move(*on_device));
    device_encoder.push("image", image);
    device_encoder.input_source_device("image", holoscan::DeviceId{0});
    device_encoder.capture_snapshot<schema::EncodedVideoFrameT>("bitstream");
    fakes().encode = Behavior::kTimesOut;
    hung_gpu().hung = true;
    const auto result = device_encoder.run();
    hung_gpu().hung = false;
    fakes().encode = Behavior::kWorks;
    VERIFY_MSG(!result.ok() && result.describe_failure().find("kTimeout") != std::string::npos,
               result.describe_failure());
    VERIFY_MSG(hung_gpu().frees == 0, std::to_string(hung_gpu().frees) + " frees on a hung GPU");
  }

  hung_gpu().unbounded_waits = 0;
  auto decoder = holoscan::testing::create_operator_test<VideoDecoderOp>(decoder_config());
  schema::EncodedVideoFrameT unit = unit_message();
  auto copy = unit.data->copy_to(DLDevice{kDLCUDA, 0});
  VERIFY(copy && cudaDeviceSynchronize() == cudaSuccess);
  if (!copy) return;
  unit.data = std::make_shared<holoscan::Tensor>(std::move(*copy));
  decoder.push("bitstream", unit);  // In device memory: copied to the host first.
  decoder.input_source_device("bitstream", holoscan::DeviceId{0});
  decoder.output_device("image", holoscan::DeviceId{0});
  decoder.capture_snapshot<holoscan::schema::ImageT>("image");
  hung_gpu().hung = true;
  const auto decoded = decoder.run();
  hung_gpu().hung = false;
  VERIFY_MSG(!decoded.ok() && decoded.describe_failure().find("kTimeout") != std::string::npos,
             decoded.describe_failure());
  VERIFY_MSG(hung_gpu().unbounded_waits == 0,
             std::to_string(hung_gpu().unbounded_waits) + " waits without a deadline");
}

// An image held for the next compute() (two frames from the second access unit, one image per
// compute()): on a GPU that then hangs, the wait for the reads of its emit, in the third
// compute(), ends at its deadline with kTimeout.
void check_held_image_wait() {
  reset_fakes();
  hung_gpu().unbounded_waits = 0;
  fakes().hold_back = true;
  fakes().hang_after_two = true;
  VideoDecoderConfig config = decoder_config();
  config.max_images_per_compute = 1;
  auto decoder = holoscan::testing::create_operator_test<VideoDecoderOp>(config);
  for (std::int64_t i = 0; i < 3; ++i) {
    schema::EncodedVideoFrameT unit = unit_message();
    unit.pts += i;
    decoder.push("bitstream", unit);
  }
  decoder.output_device("image", holoscan::DeviceId{0});
  decoder.capture_snapshot<holoscan::schema::ImageT>("image");
  const auto decoded = decoder.run();
  hung_gpu().hung = false;
  reset_fakes();
  VERIFY_MSG(!decoded.ok() && decoded.describe_failure().find("kTimeout") != std::string::npos &&
                 decoded.describe_failure().find("held images") != std::string::npos,
             decoded.describe_failure());
  VERIFY_MSG(hung_gpu().unbounded_waits == 0,
             std::to_string(hung_gpu().unbounded_waits) + " waits without a deadline");
}

// Access unit `index` of a stream of keyframes, with its own pts and header.
schema::EncodedVideoFrameT numbered_unit(std::int64_t index, std::int64_t pts) {
  schema::EncodedVideoFrameT unit = unit_message();
  unit.header = std::make_shared<holoscan::schema::HeaderT>(*unit.header);
  unit.header->device_sequence = static_cast<std::uint32_t>(index + 1);
  unit.pts = pts;
  return unit;
}

// The device_sequence of each image a decoder run emitted, or nothing when it failed.
std::vector<std::uint32_t> sequences(const std::vector<schema::EncodedVideoFrameT>& units,
                                     const VideoDecoderConfig& config, std::string* log) {
  auto decoder = holoscan::testing::create_operator_test<VideoDecoderOp>(config);
  for (const auto& unit : units) decoder.push("bitstream", unit);
  decoder.output_device("image", holoscan::DeviceId{0});
  decoder.capture_snapshot<holoscan::schema::ImageT>("image");
  std::vector<std::uint32_t> result;
  const std::string text = test::output_of([&] {
    const auto decoded = decoder.run();
    VERIFY_MSG(decoded.ok(), decoded.describe_failure());
    if (!decoded.ok()) return;
    for (const auto& image : decoded.snapshots<holoscan::schema::ImageT>("image")) {
      const auto meta = image.metadata();
      result.push_back(meta.header ? meta.header->device_sequence : 0U);
    }
  });
  if (log != nullptr) *log = text;
  return result;
}

// With room for 1 image per compute(), the frame the decoder hands out with the next access
// unit's (as Jetson Orin's gives a stream's first frames late) is held and emitted first by the
// next compute(), the last one by the end-of-stream marker: none is lost, and the order and the
// headers hold.
void check_held_images() {
  reset_fakes();
  fakes().hold_back = true;
  VideoDecoderConfig config = decoder_config();
  config.max_images_per_compute = 1;
  std::vector<schema::EncodedVideoFrameT> units;
  for (std::int64_t i = 0; i < 4; ++i) units.push_back(numbered_unit(i, i));
  schema::EncodedVideoFrameT marker = units.back();
  marker.data = host_tensor({}, {0});
  marker.end_of_stream = true;
  units.push_back(marker);
  std::string log;
  const auto order = sequences(units, config, &log);
  reset_fakes();
  VERIFY_MSG((order == std::vector<std::uint32_t>{1, 2, 3, 4}),
             std::to_string(order.size()) + " images");
  VERIFY_MSG(log.find("copied and emitted first in the next ones") != std::string::npos,
             "no image was held");
}

// With low latency, an image whose pts is lower than the one before it (a stream with B-frames,
// which Jetson Orin's decoder then hands out in decode order) makes VideoDecoderOp warn; pts that
// only increase do not, nor a lower pts that starts a new stream after end_of_stream.
void check_order_warning() {
  reset_fakes();
  std::vector<schema::EncodedVideoFrameT> units;
  for (std::int64_t i = 0; i < 3; ++i) units.push_back(numbered_unit(i, 10 * i));
  std::string log;
  VERIFY(sequences(units, decoder_config(), &log).size() == 3);
  VERIFY_MSG(log.find("turn low_latency off") == std::string::npos, "warned for increasing pts");
  units = {numbered_unit(0, 0), numbered_unit(1, 30), numbered_unit(2, 10), numbered_unit(3, 20)};
  VERIFY(sequences(units, decoder_config(), &log).size() == 4);
  VERIFY_MSG(log.find("pts 10 came out after one with pts 30") != std::string::npos,
             "no warning for images out of presentation order");
  schema::EncodedVideoFrameT end = numbered_unit(1, 30);
  end.data = host_tensor({}, {0});
  end.end_of_stream = true;
  units = {numbered_unit(0, 30), end, numbered_unit(1, 10)};
  VERIFY(sequences(units, decoder_config(), &log).size() == 2);
  VERIFY_MSG(log.find("turn low_latency off") == std::string::npos,
             "warned for a new stream after end_of_stream");
}

// A run that stops while the hardware is waited for stops at once, without a failure from the
// operator: its wait gives up.
void check_operator_stops() {
  reset_fakes();
  fakes().encode = Behavior::kWaitsLong;
  auto encoder = holoscan::testing::create_operator_test<VideoEncoderOp>(encoder_config());
  encoder.push("image", image_message());
  encoder.capture_snapshot<schema::EncodedVideoFrameT>("bitstream");
  const auto start = std::chrono::steady_clock::now();
  const auto result = encoder.run({.timeout = 500ms});
  const auto took = std::chrono::steady_clock::now() - start;
  VERIFY_MSG(took < std::chrono::seconds{10},
             "the run took " +
                 std::to_string(std::chrono::duration_cast<std::chrono::seconds>(took).count()) +
                 " s");
  VERIFY_MSG(result.describe_failure().find("VideoEncoderOp") == std::string::npos,
             result.describe_failure());
}

// With no GPU visible, probing does not throw: each backend that otherwise works (the fakes) is
// unavailable, its start-up check saying why.
void check_no_gpu() {
  for (const Codec codec : {Codec::kH264, Codec::kH265}) {
    std::vector<BackendStatus> statuses;
    const bool threw =
        test::throws<std::exception>([&] { statuses = probe_encoder_backends(codec); });
    VERIFY_MSG(!threw, "probing threw");
    for (const BackendStatus& status : statuses) {
      VERIFY_MSG(
          !status.available && status.detail.find("start-up check failed") != std::string::npos,
          std::string(backend_name(status.backend)) + ": " + status.detail);
    }
  }
}

// A hung nvcodec engine fails its start-up check within seconds, saying so, and auto falls
// through to v4l2; nvcodec chosen outright fails with the same reason.
void check_hung_engine() {
  const auto start = std::chrono::steady_clock::now();
  const auto encoders = probe_encoder_backends(Codec::kH264);
  const auto took = std::chrono::steady_clock::now() - start;
  VERIFY_MSG(took < std::chrono::seconds{5},
             "probing took " +
                 std::to_string(std::chrono::duration_cast<std::chrono::seconds>(took).count()) +
                 " s");
  VERIFY(encoders.size() == 2 && !encoders[0].available && encoders[1].available);
  VERIFY_MSG(encoders[0].detail.find("may be hung") != std::string::npos &&
                 encoders[0].detail.find("reboot") != std::string::npos,
             encoders[0].detail);
  const auto decoders = probe_decoder_backends(Codec::kH264);
  VERIFY(decoders.size() == 2 && !decoders[0].available && decoders[1].available);
  EncoderSettings automatic;
  automatic.backend = Backend::kAuto;
  VERIFY(VideoEncoder(automatic).backend() == Backend::kV4l2);
  VERIFY(VideoDecoder(Codec::kH264, Backend::kAuto).backend() == Backend::kV4l2);
  bool said_why = false;
  try {
    (void)VideoEncoder(settings());
  } catch (const std::runtime_error& error) {
    said_why = std::string(error.what()).find("may be hung") != std::string::npos;
  }
  VERIFY(said_why);
}

}  // namespace
}  // namespace holoscan::codec

int main(int argc, char** argv) {
  using namespace holoscan::codec;  // NOLINT(build/namespaces)
  if (argc > 1 && std::string(argv[1]) == "no-gpu") {
    // Run with no CUDA device visible: probing reports every backend unavailable, saying why.
    fakes().v4l2 = true;
    return test::run({{"probing without a GPU reports, not throws", check_no_gpu}});
  }
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::cout << "SKIPPED: no CUDA device\n";
    return test::kSkipped;
  }
  if (argc > 1 && std::string(argv[1]) == "hung") {
    fakes().nvcodec_hung = true;
    fakes().v4l2 = true;
    return test::run({{"a hung engine fails its start-up check", check_hung_engine}});
  }
  // Probed (and checked) once, before the cases count sessions.
  for (const Codec codec : {Codec::kH264, Codec::kH265}) {
    (void)probe_encoder_backends(codec);
  }
  return test::run({
      {"a timeout drops the encoder's session", check_encoder_timeout},
      {"a timeout drops the decoder's session", check_decoder_timeout},
      {"a stop check ends a wait", check_stop_check},
      {"damaged and late frames stay counted", check_counts_kept},
      {"a stuck session keeps its frame", check_stuck_session},
      {"parameter sets alone leave no pts behind", check_parameter_sets_alone},
      {"a hidden RASL picture leaves no pts behind", check_rasl_after_cra},
      {"the image reader refuses malformed tensors", check_image_reader},
      {"the operators report a timeout as kTimeout", check_operator_timeouts},
      {"the operators bound their own stream waits", check_operator_stream_waits},
      {"the wait for a held image's emit is bounded", check_held_image_wait},
      {"images held for room keep their order and headers", check_held_images},
      {"images out of presentation order with low latency warn", check_order_warning},
      {"a stopping run ends the encoder's wait", check_operator_stops},
  });
}
