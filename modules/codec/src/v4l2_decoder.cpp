// SPDX-FileCopyrightText: Copyright (c) 2026 zozo
// SPDX-License-Identifier: Apache-2.0
//
// The v4l2 decoder: the Jetson's NVDEC through /dev/v4l2-nvdec. Its frames come out block-linear,
// in buffers the driver allocates; VPI's VIC backend lays each one out pitch-linear into device
// memory, which is what the sink reads.
//
// VPI is loaded at run time, and privately (RTLD_LOCAL): loaded into the global namespace, its
// libraries make the V4L2 encoder in the same process fail to set up its VIC.

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <linux/videodev2.h>              // NOLINT(build/include_order)
#include <sys/stat.h>                     // NOLINT(build/include_order)
#include <vpi/Event.h>                    // NOLINT(build/include_order)
#include <vpi/Image.h>                    // NOLINT(build/include_order)
#include <vpi/Status.h>                   // NOLINT(build/include_order)
#include <vpi/Stream.h>                   // NOLINT(build/include_order)
#include <vpi/algo/ConvertImageFormat.h>  // NOLINT(build/include_order)

#include "backend.hpp"
#include "v4l2_device.hpp"
#include "v4l2_nv_extensions.hpp"
#include "v4l2_pacing.hpp"
#include "wait.hpp"

namespace holoscan::codec::detail {
namespace {

using std::chrono_literals::operator""ms;

constexpr v4l2_buf_type kCoded = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;    // Access units in.
constexpr v4l2_buf_type kFrames = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;  // Frames out.
constexpr std::uint32_t kCodedBuffers = 4;
// The largest access unit the decoder takes.
constexpr std::uint32_t kCodedBufferBytes = 8U << 20;
// Frame buffers beyond the decoder's minimum.
constexpr std::uint32_t kExtraFrameBuffers = 2;
// Longest wait for a free input buffer, for the frame of an access unit just queued (longer
// before the stream's first frame), and for the decoder to set up its frame buffers.
constexpr auto kInputTimeout = 2000ms;
constexpr auto kFrameTimeout = 200ms;
constexpr auto kWarmUpTimeout = 500ms;
constexpr auto kSetUpTimeout = 3000ms;

std::uint32_t coded_format(Codec codec) {
  return codec == Codec::kH264 ? V4L2_PIX_FMT_H264 : v4l2_nv::kPixFmtH265;
}

// The VPI 4 functions the decoder uses.
struct Vpi {
  decltype(&vpiStreamCreate) stream_create{};
  decltype(&vpiStreamDestroy) stream_destroy{};
  decltype(&vpiEventCreate) event_create{};
  decltype(&vpiEventDestroy) event_destroy{};
  decltype(&vpiEventRecord) event_record{};
  decltype(&vpiEventQuery) event_query{};
  decltype(&vpiImageCreateWrapper) image_create_wrapper{};
  decltype(&vpiImageDestroy) image_destroy{};
  decltype(&vpiImageGetFormat) image_get_format{};
  decltype(&vpiImageGetSize) image_get_size{};
  decltype(&vpiImageFormatSetMemLayout) format_set_mem_layout{};
  decltype(&vpiSubmitConvertImageFormat) submit_convert_image_format{};
  decltype(&vpiGetLastStatusMessage) last_status_message{};
  std::string error;
};

template <typename Function>
bool bind(void* handle, const char* name, Function& target) {
  target = reinterpret_cast<Function>(dlsym(handle, name));
  return target != nullptr;
}

Vpi load_vpi() {
  Vpi vpi;
  void* handle = dlopen("libnvvpi.so.4", RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    const char* message = dlerror();
    vpi.error = std::string("VPI 4: ") + (message != nullptr ? message : "not found");
    return vpi;
  }
  const bool bound = bind(handle, "vpiStreamCreate", vpi.stream_create) &&
                     bind(handle, "vpiStreamDestroy", vpi.stream_destroy) &&
                     bind(handle, "vpiEventCreate", vpi.event_create) &&
                     bind(handle, "vpiEventDestroy", vpi.event_destroy) &&
                     bind(handle, "vpiEventRecord", vpi.event_record) &&
                     bind(handle, "vpiEventQuery", vpi.event_query) &&
                     bind(handle, "vpiImageCreateWrapper", vpi.image_create_wrapper) &&
                     bind(handle, "vpiImageDestroy", vpi.image_destroy) &&
                     bind(handle, "vpiImageGetFormat", vpi.image_get_format) &&
                     bind(handle, "vpiImageGetSize", vpi.image_get_size) &&
                     bind(handle, "vpiImageFormatSetMemLayout", vpi.format_set_mem_layout) &&
                     bind(handle, "vpiSubmitConvertImageFormat", vpi.submit_convert_image_format) &&
                     bind(handle, "vpiGetLastStatusMessage", vpi.last_status_message);
  if (!bound) {
    vpi.error = "libnvvpi.so.4 lacks the functions the v4l2 decoder needs";
  }
  return vpi;
}

const Vpi& vpi() {
  // Never destroyed: a start-up check left running at exit (video_codec.cpp) may still use it.
  static const auto* const loaded = new Vpi(load_vpi());
  return *loaded;
}

void check_vpi(VPIStatus status, const char* what) {
  if (status == VPI_SUCCESS) {
    return;
  }
  char message[VPI_MAX_STATUS_MESSAGE_LENGTH] = {};
  vpi().last_status_message(message, sizeof(message));
  throw std::runtime_error(std::string("v4l2 decoder: ") + what + ": " + message);
}

class V4l2Decoder final : public DecoderBackend {
 public:
  V4l2Decoder(Codec codec, bool low_latency)
      : device_(kV4l2DecoderDevice), low_latency_(low_latency) {
    // A constructor that throws runs no destructor: release what was set up so far.
    struct ReleaseOnFailure {
      V4l2Decoder& decoder;
      int exceptions = std::uncaught_exceptions();
      ~ReleaseOnFailure() {
        if (std::uncaught_exceptions() > exceptions) decoder.release();
      }
    } release_on_failure{*this};
    if (!vpi().error.empty()) {
      throw std::runtime_error("v4l2 decoder: " + vpi().error);
    }
    v4l2_format coded{};
    coded.type = kCoded;
    coded.fmt.pix_mp.pixelformat = coded_format(codec);
    coded.fmt.pix_mp.num_planes = 1;
    coded.fmt.pix_mp.plane_fmt[0].sizeimage = kCodedBufferBytes;
    device_.check_ioctl(VIDIOC_S_FMT, &coded, "v4l2 decoder: setting the stream format");
    // Each input buffer holds one whole access unit, so the decoder need not wait for the next
    // one to find where it ends.
    device_.set_control(v4l2_nv::kCidDisableCompleteFrameInput, 0,
                        "v4l2 decoder: taking whole frames");
    if (low_latency) {
      // Otherwise the decoder holds frames back for reordering the stream does not need.
      device_.set_control(v4l2_nv::kCidDisableDpb, 1, "v4l2 decoder: turning frame reordering off");
    }
    v4l2_event_subscription event{};
    event.type = v4l2_nv::kEventResolutionChange;
    device_.check_ioctl(VIDIOC_SUBSCRIBE_EVENT, &event,
                        "v4l2 decoder: subscribing to resolution changes");
    event.type = V4L2_EVENT_EOS;
    device_.check_ioctl(VIDIOC_SUBSCRIBE_EVENT, &event,
                        "v4l2 decoder: subscribing to end of stream");
    coded_buffers_ = device_.request_buffers(kCoded, kCodedBuffers, 1);
    device_.stream_on(kCoded);
    check_vpi(vpi().stream_create(VPI_BACKEND_VIC, &vpi_stream_), "vpiStreamCreate");
    check_vpi(vpi().event_create(VPI_BACKEND_VIC, &vic_done_), "vpiEventCreate");
  }

  ~V4l2Decoder() override { release(); }

  void decode(std::span<const std::uint8_t> access_unit, std::uint64_t id, bool gives_frame,
              cudaStream_t stream, const FrameSink& sink) override {
    if (access_unit.size() > coded_buffers_.front().planes[0].length) {
      throw std::runtime_error("v4l2 decoder: an access unit of " +
                               std::to_string(access_unit.size()) + " bytes exceeds the " +
                               std::to_string(coded_buffers_.front().planes[0].length) +
                               "-byte input buffers");
    }
    const std::uint32_t index = free_coded_buffer(stream, sink);
    std::memcpy(coded_buffers_[index].planes[0].data, access_unit.data(), access_unit.size());
    device_.queue(kCoded, index, {static_cast<std::uint32_t>(access_unit.size())}, id);
    coded_buffers_[index].queued = true;
    // Low latency: the frame follows within a few milliseconds, so wait for it, unless the decoder
    // has fallen behind (LowLatencyPacing). Otherwise the decoder holds frames back, and hands
    // them out with later access units or at flush(). At the start of a stream the decoder first
    // sets up its frame buffers, and gives its first frames one or two access units late; after
    // that, each access unit's frame follows within a few milliseconds.
    if (frame_buffers_.empty()) {
      if (!poll_until([&] { return collect(stream, sink) && !frame_buffers_.empty(); },
                      kSetUpTimeout, "v4l2 decoder: setting up for the stream")) {
        throw_timeout("v4l2 decoder: setting up for the stream", kSetUpTimeout);
      }
      return;
    }
    const bool own_frame = low_latency_ && pacing_.wait_for(id, gives_frame, shown_, last_shown_);
    const bool came = poll_until(
        [&] { return collect(stream, sink) && (!own_frame || (shown_ && last_shown_ >= id)); },
        shown_ ? kFrameTimeout : kWarmUpTimeout, "v4l2 decoder: decoding a frame");
    if (own_frame && shown_ && !came) {
      // Behind: this frame and maybe a few more come with later access units.
      pacing_.timed_out();
    }
  }

  [[nodiscard]] std::uint64_t late() const noexcept override { return pacing_.late(); }

  // The decoder hands its frames the input buffers' timestamps in the order the buffers went in,
  // so with B-frames, frame and timestamp differ. With low latency the stream has none.
  [[nodiscard]] bool exact_ids() const noexcept override { return low_latency_; }

  void flush(cudaStream_t stream, const FrameSink& sink) override {
    // An empty input buffer ends the stream. The decoder then returns every frame it holds and
    // posts V4L2_EVENT_EOS; Jetson Orin's decoder (L4T R39.2) returns no empty frame buffer after
    // the last frame, as V4L2 drains do elsewhere, and ignores V4L2_DEC_CMD_STOP.
    const std::uint32_t index = free_coded_buffer(stream, sink);
    end_of_stream_ = false;  // Only the end this empty buffer asks for counts.
    device_.queue(kCoded, index, {0}, 0);
    coded_buffers_[index].queued = true;
    bool ended = false;
    if (!poll_until([&] { return collect(stream, sink, &ended) && ended; }, kInputTimeout,
                    "v4l2 decoder: ending the stream")) {
      // Frames it still held would be lost without a word.
      throw_timeout("v4l2 decoder: ending the stream", kInputTimeout);
    }
  }

 private:
  // A free input buffer, waiting (and handing out finished frames) until one comes back.
  std::uint32_t free_coded_buffer(cudaStream_t stream, const FrameSink& sink) {
    std::uint32_t index = 0;
    const bool found = poll_until(
        [&] {
          V4l2Device::Dequeued done;
          while (device_.dequeue(kCoded, 1, done)) {
            coded_buffers_[done.index].queued = false;
          }
          collect(stream, sink);
          for (index = 0; index < coded_buffers_.size(); ++index) {
            if (!coded_buffers_[index].queued) return true;
          }
          return false;
        },
        kInputTimeout, "v4l2 decoder: waiting for an input buffer");
    if (!found) {
      throw_timeout("v4l2 decoder: waiting for an input buffer", kInputTimeout);
    }
    return index;
  }

  // Handles a pending resolution change and hands every finished frame to `sink`, setting `ended`
  // once the stream's last frame is out. Returns true so that it can serve as a poll_until()
  // condition together with its flags.
  bool collect(cudaStream_t stream, const FrameSink& sink, bool* ended = nullptr) {
    // On Jetson Orin (L4T R39.2), every frame was ready by the time the decoder posted the end of
    // the stream (measured over 34 flushes): the stream has ended once a call that began after the
    // event, with no new frame buffers, has collected what is left.
    const bool after_end = end_of_stream_;
    bool restarted = false;
    v4l2_event event{};
    while (device_.ioctl(VIDIOC_DQEVENT, &event) == 0) {
      if (event.type == v4l2_nv::kEventResolutionChange) {
        // The frames finished at the old size come out first: start_frames() turns the frame
        // buffers off, which would drop them. An empty one among them does not end the stream.
        collect_frames(stream, sink, nullptr);
        start_frames();
        restarted = true;
      } else if (event.type == V4L2_EVENT_EOS) {
        end_of_stream_ = true;
      }
    }
    if (after_end && !restarted && ended != nullptr) *ended = true;
    collect_frames(stream, sink, ended);
    return true;
  }

  // Hands every finished frame to `sink`, setting `ended` at an empty frame buffer.
  void collect_frames(cudaStream_t stream, const FrameSink& sink, bool* ended) {
    if (frame_buffers_.empty()) {
      return;
    }
    V4l2Device::Dequeued done;
    while (device_.dequeue(kFrames, frame_planes_, done)) {
      if (done.used[0] == 0) {
        if (ended != nullptr) *ended = true;
        continue;
      }
      deliver(frame_buffers_[done.index], done.timestamp_us, stream, sink);
      device_.queue(kFrames, done.index, std::vector<std::uint32_t>(frame_planes_, 0), 0);
      shown_ = true;
      last_shown_ = done.timestamp_us;
    }
  }

  // (Re)allocates the frame buffers at the stream's new size.
  void start_frames() {
    stop_frames();
    v4l2_format format{};
    format.type = kFrames;
    device_.check_ioctl(VIDIOC_G_FMT, &format, "v4l2 decoder: reading the frame format");
    frame_planes_ = format.fmt.pix_mp.num_planes;
    v4l2_control minimum{};
    minimum.id = V4L2_CID_MIN_BUFFERS_FOR_CAPTURE;
    device_.check_ioctl(VIDIOC_G_CTRL, &minimum, "v4l2 decoder: reading the frame buffer count");
    frame_buffers_ = device_.request_buffers(
        kFrames, static_cast<std::uint32_t>(minimum.value) + kExtraFrameBuffers, frame_planes_);
    device_.stream_on(kFrames);
    for (std::uint32_t i = 0; i < frame_buffers_.size(); ++i) {
      device_.queue(kFrames, i, std::vector<std::uint32_t>(frame_planes_, 0), 0);
    }
  }

  // Waits, at most kEngineTimeout, for the VIC to finish the work queued on vpi_stream_. Not
  // stoppable: the VIC writes into output_ and reads the frame buffers, which must not be released
  // while it runs. One that does not finish leaves stuck_ set, and its memory is then never
  // released.
  // @throws DeviceTimeout, or std::runtime_error from VPI.
  void wait_for_vic(const char* what) {
    check_vpi(vpi().event_record(vic_done_, vpi_stream_), "vpiEventRecord");
    VPIStatus status = VPI_SUCCESS;
    const auto done = [&] {
      VPIEventState state = VPI_EVENT_STATE_NOT_SIGNALED;
      status = vpi().event_query(vic_done_, &state);
      return status != VPI_SUCCESS || state == VPI_EVENT_STATE_SIGNALED;
    };
    const StopScope vic_finishes(StopCheck{});
    if (!poll_until(done, kEngineTimeout, what, kSpinTime)) {
      stuck_ = true;
      throw_timeout(what, kEngineTimeout);
    }
    check_vpi(status, what);
  }

  // Stops the device and releases its buffers, the VPI objects and the output; for the destructor,
  // and a constructor that fails part way. What a VIC that does not finish may still use (the
  // frame buffers, the output, the VPI objects) is left as it is.
  void release() noexcept {
    device_.stream_off(kCoded);
    device_.release_buffers(kCoded, coded_buffers_);
    if (vpi_stream_ != nullptr && vic_done_ != nullptr && !stuck_) {
      try {
        wait_for_vic("v4l2 decoder: the VIC's last conversion");
      } catch (...) {
        stuck_ = true;
      }
    }
    if (stuck_) {
      return;
    }
    stop_frames();
    if (vic_done_ != nullptr) {
      vpi().event_destroy(vic_done_);
      vic_done_ = nullptr;
    }
    if (output_image_ != nullptr) {
      vpi().image_destroy(output_image_);
      output_image_ = nullptr;
    }
    if (vpi_stream_ != nullptr) {
      vpi().stream_destroy(vpi_stream_);
      vpi_stream_ = nullptr;
    }
    free_device(output_);
    output_ = nullptr;
  }

  void stop_frames() {
    if (frame_buffers_.empty()) {
      return;
    }
    device_.stream_off(kFrames);
    device_.release_buffers(kFrames, frame_buffers_);
  }

  // Lays one decoded frame out pitch-linear in device memory and hands it to `sink`.
  void deliver(const V4l2Buffer& buffer, std::uint64_t id, cudaStream_t stream,
               const FrameSink& sink) {
    // A wrapper sees the buffer's contents as they were when it was made, so each frame needs a
    // new one.
    VPIImageData data{};
    data.bufferType = VPI_IMAGE_BUFFER_NVBUFFER;
    data.buffer.fd = buffer.planes[0].dmabuf;
    VPIImage input = nullptr;
    check_vpi(vpi().image_create_wrapper(&data, nullptr, VPI_BACKEND_VIC, &input),
              "wrapping a decoded frame");
    struct Destroy {
      const V4l2Decoder& decoder;
      VPIImage image;
      ~Destroy() {
        if (!decoder.stuck_) vpi().image_destroy(image);  // Else the VIC may still read it.
      }
    } destroy{*this, input};
    std::int32_t width = 0;
    std::int32_t height = 0;
    VPIImageFormat format = 0;
    check_vpi(vpi().image_get_size(input, &width, &height), "vpiImageGetSize");
    check_vpi(vpi().image_get_format(input, &format), "vpiImageGetFormat");
    ensure_output(width, height, format);
    check_vpi(vpi().submit_convert_image_format(vpi_stream_, VPI_BACKEND_VIC, input, output_image_,
                                                nullptr),
              "converting a decoded frame");
    wait_for_vic("v4l2 decoder: the VIC converting a frame");
    const Nv12Frame frame{
        .luma = output_,
        .luma_pitch = output_pitch_,
        .chroma = output_ + output_pitch_ * static_cast<std::size_t>(height),
        .chroma_pitch = output_pitch_,
        .width = width,
        .height = height,
    };
    sink(frame, id);
    // The next frame is converted into the same memory. Not stoppable, as the sink's work reads
    // it: only its deadline ends the wait early.
    const StopScope work_finishes(StopCheck{});
    try {
      sync_stream(stream, "v4l2 decoder: the sink's work on a frame");
    } catch (const DeviceTimeout&) {
      stuck_ = true;  // The work may still read the output: it is never released.
      throw;
    }
  }

  // The pitch-linear NV12 image VIC writes into, (re)made for a new size or format.
  void ensure_output(int width, int height, VPIImageFormat block_linear) {
    if (output_image_ != nullptr && width == output_width_ && height == output_height_ &&
        block_linear == output_source_format_) {
      return;
    }
    if (output_image_ != nullptr) {
      vpi().image_destroy(output_image_);
      output_image_ = nullptr;
    }
    free_device(output_);
    output_ = nullptr;
    void* memory = nullptr;
    check_cuda(cudaMallocPitch(&memory, &output_pitch_, static_cast<std::size_t>(width),
                               static_cast<std::size_t>(height + height / 2)),
               "v4l2 decoder: cudaMallocPitch");
    output_ = static_cast<std::uint8_t*>(memory);
    VPIImageData data{};
    data.bufferType = VPI_IMAGE_BUFFER_CUDA_PITCH_LINEAR;
    VPIImageBufferPitchLinear& pitch = data.buffer.pitch;
    pitch.format = vpi().format_set_mem_layout(block_linear, VPI_MEM_LAYOUT_PITCH_LINEAR);
    pitch.numPlanes = 2;
    pitch.planes[0].pixelType = VPI_PIXEL_TYPE_U8;
    pitch.planes[0].width = width;
    pitch.planes[0].height = height;
    pitch.planes[0].pitchBytes = static_cast<std::int32_t>(output_pitch_);
    pitch.planes[0].pBase = output_;
    pitch.planes[1].pixelType = VPI_PIXEL_TYPE_2U8;
    pitch.planes[1].width = width / 2;
    pitch.planes[1].height = height / 2;
    pitch.planes[1].pitchBytes = static_cast<std::int32_t>(output_pitch_);
    pitch.planes[1].pBase = output_ + output_pitch_ * static_cast<std::size_t>(height);
    check_vpi(vpi().image_create_wrapper(&data, nullptr, VPI_BACKEND_VIC, &output_image_),
              "wrapping the output frame");
    output_width_ = width;
    output_height_ = height;
    output_source_format_ = block_linear;
  }

  V4l2Device device_;
  bool low_latency_;
  // Whether the decoder has posted the end of the stream (V4L2_EVENT_EOS), after flush().
  bool end_of_stream_{};
  // Whether a frame has come out of this stream yet, and the id of the latest one.
  bool shown_{};
  std::uint64_t last_shown_{};
  // With low latency, whether to wait for each access unit's frame.
  LowLatencyPacing pacing_;
  std::vector<V4l2Buffer> coded_buffers_;
  std::vector<V4l2Buffer> frame_buffers_;
  std::uint32_t frame_planes_{2};
  VPIStream vpi_stream_{};
  // Signalled when the VIC has done the work queued on vpi_stream_.
  VPIEvent vic_done_{};
  // Whether the VIC or the GPU may still use the frame buffers or the output, after a wait for
  // them timed out.
  bool stuck_{};
  VPIImage output_image_{};
  std::uint8_t* output_{};
  std::size_t output_pitch_{};
  int output_width_{};
  int output_height_{};
  VPIImageFormat output_source_format_{};
};

bool device_exists(const char* path) {
  struct stat info{};
  return ::stat(path, &info) == 0;
}

}  // namespace

Probe probe_v4l2_decoder(Codec codec) {
  if (!device_exists(kV4l2DecoderDevice)) {
    return {.available = false, .detail = std::string("no ") + kV4l2DecoderDevice};
  }
  if (!v4l2_library_error().empty()) {
    return {.available = false, .detail = v4l2_library_error()};
  }
  if (!vpi().error.empty()) {
    return {.available = false, .detail = vpi().error};
  }
  try {
    const V4l2Device device(kV4l2DecoderDevice);
    const auto formats = device.formats(kCoded);
    if (std::find(formats.begin(), formats.end(), coded_format(codec)) == formats.end()) {
      return {
          .available = false,
          .detail = std::string(kV4l2DecoderDevice) + " has no " + std::string(codec_name(codec))};
    }
    return {.available = true,
            .detail = std::string("NVDEC through ") + kV4l2DecoderDevice + ", VIC through VPI"};
  } catch (const std::exception& error) {
    return {.available = false, .detail = error.what()};
  }
}

std::unique_ptr<DecoderBackend> create_v4l2_decoder(Codec codec, bool low_latency) {
  return std::make_unique<V4l2Decoder>(codec, low_latency);
}

}  // namespace holoscan::codec::detail
