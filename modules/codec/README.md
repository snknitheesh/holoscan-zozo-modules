# holoscan-codec

A Holoscan SDK 5 Module that encodes images to H.264 or H.265 and decodes them back, on the GPU's
hardware video engines (NVENC and NVDEC), for recording or streaming camera frames from inside a
graph. `VideoEncoderOp` takes images and emits one Annex-B access unit per image, and can write the
raw stream to a file; `VideoDecoderOp` takes access units and emits images in device memory. The
[Codec demo](../../applications/codec/) runs both end to end.

What it adds to other Holoscan video operators: one pair of operators for NVENC and NVDEC on
discrete GPUs and Jetson Thor and for Jetson Orin's V4L2 codec devices, RGB, BGR, RGBA, BGRA or
NV12 images in, raw Annex-B access units out (no container), and the images' headers and capture
times carried through the stream.

| | |
| --- | --- |
| CMake package | `find_package(holoscan-codec)` |
| Targets | `holoscan::codec` |
| Headers | `<holoscan/codec/...>` |
| C++ namespace | `holoscan::codec` |
| Debian package | `holoscan-codec` |
| Platforms | x86_64; aarch64 (Jetson Thor, JetPack 7.2; Jetson Orin, JetPack 7.2, not yet verified at this version) |

## Operators

### `VideoEncoderOp`

| Port | Type | |
| --- | --- | --- |
| `image` (input) | `holoscan::schema::ImageT` | RGB8, BGR8, RGBA8, BGRA8, or NV12 with its two plane layouts; in CUDA device memory, or host memory at the cost of a copy (logged once); at least 160 pixels on each side |
| `bitstream` (output) | `holoscan::codec::schema::EncodedVideoFrameT` | One access unit per image |

`VideoEncoderConfig` holds the `EncoderSettings` and the largest image size, which sizes the
output (`max_width` x `max_height` x 1.5 bytes per access unit), an optional `output_path` for the
raw stream, `allow_resolution_change`, and `frames_per_stream` (see
[End of stream](#end-of-stream)):

| Setting | Default | |
| --- | --- | --- |
| `codec` | `kH264` | `kH264` or `kH265` (Main, 8-bit 4:2:0) |
| `backend` | `kNvcodec` | `kNvcodec`, `kV4l2`, or `kAuto` (opt-in); see [Backends](#backends) |
| `rate_control` | `kVbr` | `kCbr`, `kVbr` (peak `max_bitrate`, 0 for twice `bitrate`), or `kConstQp` |
| `bitrate` | 8 000 000 | Bits per second, for `kCbr` and `kVbr` |
| `qp` | 23 | The quantizer for `kConstQp`, 0 (best) to 51: the "CRF-like" quality setting, a fixed quality whose bitrate follows the content |
| `gop` | 30 | Frames from one keyframe to the next: frame *n* of a stream is an IDR keyframe exactly when *n* % `gop` == 0 |
| `preset` | `kFast` | `kFast`, `kMedium`, `kQuality`: NVENC's P1, P4, P7; the V4L2 encoder's UltraFast, Medium, Slow |
| `low_latency` | `true` | NVENC's ultra-low-latency tuning, a one-frame VBV with a bitrate, and one reference frame, so a low-latency decoder shows each frame at once. Off: NVENC's high-quality tuning |
| `frame_rate` | 30 | The rate the rate control plans for |

Every stream has I and P frames only (no B-frames), each frame comes out as soon as it is encoded,
and every keyframe starts with its parameter sets (VPS for H.265, SPS, PPS), so a decoder can join
the stream at any keyframe. RGB is converted to NV12 on the GPU with the BT.709 matrix in limited
range, which NVENC also writes into the stream's VUI.

Each `EncodedVideoFrame` ([schema](schemas/encoded_video_frame.fbs)) carries the image's header,
unchanged, the codec, the image's width and height, the `pts` (the header's
`capture_timestamp_ns`, else the sample's capture time, else the frame's index at `frame_rate`),
whether it is a keyframe, its index in the stream, whether it ends the stream, and the access unit
as a uint8 tensor in host memory, start codes included. The sample keeps the image's capture time
and frame id. The `pts` orders the stream; only the header says when an image was captured.
An operator of your own that sends or receives it includes
`<holoscan/codec/encoded_video_frame_schema_traits.hpp>` (the operator headers include it), not
the generated `encoded_video_frame_generated.h`, which does not compile on its own.

`start()` chooses the backend and opens the file; when either fails, it throws, and the run fails
at startup rather than at its first frame.

An odd side is encoded one pixel larger, the last row or column repeated, as 4:2:0 needs even
sides; the message keeps the image's size and `VideoDecoderOp` crops back to it. A change of image
size starts a new stream at the new size: the next access unit is a keyframe with new parameter
sets and the frame index starts again at 0. With `allow_resolution_change` off, the frame fails
instead.

### `VideoDecoderOp`

| Port | Type | |
| --- | --- | --- |
| `bitstream` (input) | `EncodedVideoFrameT` | One access unit per sample, as `VideoEncoderOp` emits them; in host memory, or device memory at the cost of a copy (logged once) |
| `image` (output) | `holoscan::schema::ImageT` | One image per decoded frame, in CUDA device memory |

`VideoDecoderConfig` selects the backend (`kNvcodec` by default, as for the encoder), the
`output_format` (RGB8, BGR8, RGBA8, BGRA8, or NV12 as one byte tensor with its plane layouts and
`REC709` color space), the largest image, and `low_latency`. `start()` loads the backend's
libraries and opens its devices, and fails the run when the backend can decode neither codec; the
hardware session itself is built on the first keyframe, whose parameter sets give its size, and
again when the codec or the frame size changes. Access units before the first keyframe cannot be
decoded and give nothing (logged once, and counted at stop), nor does an empty access unit. A
keyframe is an IDR, a CRA or BLA picture for H.265, or for H.264 a picture with a recovery point
SEI message, as streams with intra refresh and open GOPs have, each with its parameter sets.

Each image has its access unit's width and height and that access unit's header, unchanged: its
capture time is the one the encoded image had (none, if it had none), never the `pts`. The sample
keeps the access unit's capture time and frame id. Each decoded frame is converted (or, for NV12,
copied) straight from the decoder's memory into the output image.

With `low_latency` (the default), each image comes from the `compute()` of its own access unit,
which needs a stream with one reference frame and no reordering, as `VideoEncoderOp` makes in its
low-latency mode. Turn it off for other streams, such as those with B-frames from other encoders:
their images come some access units later, in display order, each with its own access unit's
header, and the last ones with the access unit that ends the stream. Left on for such a stream,
Jetson Orin's decoder hands the images out in decode order, not display order (each still with
its own header); `VideoDecoderOp` warns once when an image's pts is lower than the one before it.
NVDEC says which access unit each frame came from, whatever the pts. Jetson Orin's decoder does
not, so there each frame takes the smallest pts still waiting: the pts must increase in the order
the stream shows its frames, as presentation times do. On Jetson Orin, the images of a stream with
B-frames whose access units share a pts, or carry none, cannot be matched to their access units:
every image comes out, but with any of the waiting headers. `VideoDecoderOp` warns once when access
units waiting for their image share a pts. Jetson Orin's decoder gives
the first images of a stream one or two access units late, then one per access unit; when a frame
takes longer than its wait (`compute()` waits up to 200 ms for it), images come one or more
access units late until the decoder has caught up, then on time again (`VideoDecoderOp` warns
once, and `stop()` logs how many came late). One
`compute()` emits up to 6 images with `low_latency`, and up to 17 without (the 16 frames a stream
may hold back, and its own), which sizes the output's pool (`max_images_per_compute` sets
another bound, which without `low_latency` must be at least 17). More, as Jetson Orin's decoder
may hand out when it falls behind, are copied out of the decoder and emitted first in the next
`compute()`s, which needs another access unit (logged once): images still held when the run
stops are lost, and `stop()` logs how many.

### End of stream

A decoder without `low_latency` holds frames back until later access units, or the end of the
stream, release them. An access unit with `end_of_stream` set (data may be empty) ends the
stream: `VideoDecoderOp` decodes it, emits every frame the decoder still holds, and starts again
at the next keyframe. `VideoEncoderOp` sets it on the last access unit of each stream when
`frames_per_stream` is not 0, and starts the next stream with a keyframe; a finite source sets it
to its frame count, as the demo does. Without it, the frames still in the decoder when the run
stops are lost, and `stop()` logs how many. A frame NVDEC reports decoding errors in (from a damaged
access unit) is emitted all the same, as a player shows it: `VideoDecoderOp` warns once, and
`stop()` logs how many (Jetson Orin's decoder does not report them).

The operators log their backend once, for example:

```text
VideoEncoderOp: h264 on the nvcodec backend (NVENC on <the GPU's name>), which auto chose as the first backend that works here; vbr 8000000 bit/s, gop 30, preset fast, low latency; the CPU waits for each frame's access unit, which is copied to the output in host memory
VideoDecoderOp: h264 and h265 on the v4l2 backend (NVDEC through /dev/v4l2-nvdec, VIC through VPI), which auto chose as the first backend that works here; the CPU waits for each decoded frame before the decoder reuses its memory
```

## Backends

| Backend | Platforms | Encoding | Decoding |
| --- | --- | --- | --- |
| `kNvcodec` | x86_64 with an NVIDIA GPU; Jetson Thor (JetPack 7.2) | NVENC through the Video Codec SDK (`libnvidia-encode`), reading NV12 straight from device memory | NVDEC through the Video Codec SDK (`libnvcuvid`); each frame mapped in device memory and copied out |
| `kV4l2` | Jetson Orin (JetPack 7.2; not yet verified on hardware at this version) | NVENC through `/dev/v4l2-nvenc` and NVIDIA's libv4l2; each frame copied from device memory into the device's input buffer (pinned, so a DMA copy) | NVDEC through `/dev/v4l2-nvdec`; the block-linear frames laid out pitch-linear in device memory by the VIC, through VPI 4 |
| `kAuto` | Any | Opt-in: the first of the two that works here, probed once | The same |

`kNvcodec` is the default, which works on x86_64 and Jetson Thor; on Jetson Orin, choose `kV4l2`,
or `kAuto`, which the demo uses so that it runs everywhere. A backend that does not work here
fails with why, and names the one that does, for example
`no encoder for h264 (nvcodec): nvcodec: ...: cannot open shared object file; v4l2 works here:
choose it, or auto`. There is no CPU or CUDA fallback for a GPU without the video engines: a
software H.264 or H.265 encoder would bring its own licence and cost CPU cores per stream.

Jetson Thor also has `/dev/v4l2-nvenc` and `/dev/v4l2-nvdec`, but there NVIDIA's V4L2 plugins are a
layer over the Video Codec SDK with other buffer semantics, which the `kV4l2` backend does not
drive: where `kNvcodec` works, `kV4l2` reports itself unavailable and Jetson Thor uses `kNvcodec`.

The module links none of these libraries: it loads them at run time, so it builds and runs
anywhere, and a backend whose libraries or devices are missing is reported as unavailable with the
reason, for example
`nvcodec: libnvidia-encode.so.1: libnvcuvid.so.1: cannot open shared object file` on Jetson Orin,
whose GPU driver has no `libnvcuvid`. `probe_encoder_backends()` and `probe_decoder_backends()`
list each backend's status and reason; an operator whose backend is unavailable fails the run at
startup with that reason.

### A hung video engine

A video engine that stops answering is reset only by a reboot: user space cannot reset it. The
module turns that into a clear, fast failure:

- **At startup**, probing checks each backend by encoding and decoding one 160x160 keyframe within
  2 s. A backend that fails is unavailable, with
  `start-up check failed: the video engine did not encode and decode a 160x160 test frame within
  2 s and may be hung; rebooting the system (on a Jetson, the board) resets it`, and `kAuto` moves
  on to the next backend that works, if there is one.
- **While running**, every wait for the hardware has a deadline (5 s for one frame on `kNvcodec`,
  2 to 3 s on `kV4l2`). A wait that passes it throws `DeviceTimeout`, which the operators report as
  `ErrorCode::kTimeout`; after it, or any other failure, `VideoEncoder` and `VideoDecoder` drop
  their session, and the next frame starts a new stream. The waits also end when the run stops
  (the operators pass the run's cancellation to `set_stop_check()`).

- **In a container**, the NVIDIA Container Toolkit mounts `libnvidia-encode` and `libnvcuvid` only
  when `NVIDIA_DRIVER_CAPABILITIES` includes `video` (or is `all`, as in the repository's CI
  image), and the Jetson devices with `--runtime nvidia` (the CI runs Jetson containers with
  `--privileged` as well).
- **Video Codec SDK headers**: the interface headers (MIT) of SDK 12.1, from FFmpeg's
  [nv-codec-headers](https://github.com/FFmpeg/nv-codec-headers) n12.1.14.1, downloaded at
  configure time and checked against their SHA-256; `HOLOSCAN_CODEC_NV_CODEC_HEADERS_DIR` points
  at a local copy instead. NVENC API 12.1 needs R530 or newer, but CUDA 13, which the module
  is built with, needs R580 or newer: that is the driver the module needs.
- **VPI**: the `kV4l2` decoder loads VPI 4 privately (`RTLD_LOCAL`): loaded into the process's
  global namespace, its libraries make the V4L2 encoder in the same process fail to set up its
  VIC.

## Quality and speed

PSNR of the module's [test video](include/holoscan/codec/test_video.hpp) (a moving gradient,
color bars, and scrolling blocky text, 1280x720, 30 frames) after a round trip, as `codec_test`
measures it; the test's threshold per setting is the first column:

| Setting | Threshold, mean / worst frame | x86_64 (RTX 5090), H.264 | H.265 | Jetson Orin, H.264 | H.265 |
| --- | --- | --- | --- | --- | --- |
| `kConstQp` 20 | 38 / 36 dB | 39.9 dB, 1.95 Mbit/s | 40.9 dB, 2.47 Mbit/s | 40.1 dB, 1.95 Mbit/s | 40.8 dB, 2.43 Mbit/s |
| `kConstQp` 30 | 32 / 30 dB | 34.1 dB, 1.07 Mbit/s | 35.2 dB, 1.50 Mbit/s | 34.4 dB, 1.10 Mbit/s | 35.3 dB, 1.44 Mbit/s |
| `kConstQp` 40 | 26 / 24 dB | 28.4 dB, 0.66 Mbit/s | 29.0 dB, 0.80 Mbit/s | 28.6 dB, 0.66 Mbit/s | 29.2 dB, 0.79 Mbit/s |
| `kCbr` 8 Mbit/s | 36 / 32 dB | 40.5 dB, 5.2 Mbit/s | 39.9 dB, 4.4 Mbit/s | 41.5 dB, 3.5 Mbit/s | 41.3 dB, 4.2 Mbit/s |
| `kVbr` 2 Mbit/s | 28 / 19 dB | 30.5 dB, 1.8 Mbit/s | 30.0 dB, 1.6 Mbit/s | 37.4 dB, 1.7 Mbit/s | 32.1 dB, 1.2 Mbit/s |

The Jetson Orin columns were measured with an earlier version of the `kV4l2` backend. Jetson
Thor (`kNvcodec`) passes the same thresholds in its CI lane. With a bitrate, the worst frame is
taken after the first five, as the stream's first keyframe must fit one frame's worth of bits; easy
content takes less than the target. The RGB to NV12 conversion alone, at QP 0, gives about 51 dB.

Throughput of `VideoEncoder` and `VideoDecoder` (the demo's `--benchmark` mode), in frames per
second of the whole call (color conversion, the hardware, and the copies in and out), one stream at
a time, low latency, 8 Mbit/s at 1080p and 20 Mbit/s at 2160p, three runs of 300 frames on an
RTX 5090 (driver 595.112, Holoscan SDK 5.1, CUDA 13.2). The GPU was running other work at the
time, so these are lower bounds:

| | Encode | Decode |
| --- | --- | --- |
| H.264 1920x1080 | 366 to 395 | 419 to 437 |
| H.264 3840x2160 | 141 to 146 | 354 to 386 |
| H.265 1920x1080 | 367 to 405 | 402 to 431 |
| H.265 3840x2160 | 229 to 252 | 351 to 367 |

Jetson Thor and Jetson Orin are not measured at this version; `codec_demo --benchmark 300` measures
them. The Jetson Orin V4L2 path costs a copy into the encoder's buffers on the way in, and a VIC
conversion on the way out, with a poll of the device queues for each frame (see below).

### CPU waits and copies per frame

| Path | CPU waits | Copies |
| --- | --- | --- |
| Encoder, `kNvcodec` | 1: `nvEncLockBitstream`, for the access unit (NVENC reads the frame after the CUDA stream's conversion, through `nvEncSetIOCudaStreams`; where the driver refuses that, 1 more, for the stream) | RGB to NV12 on the GPU; the access unit, a few kB to a few hundred kB, from NVENC to a vector and from it to the output loan, both on the host |
| Encoder, `kV4l2` | 2: the copy into the device's buffer, on the CUDA stream after the conversion; polling (100 µs sleeps) for the access unit | RGB to NV12 on the GPU; the NV12 frame from device memory to the device's pinned input buffer; the access unit twice on the host, as above |
| Encoder, host images | 1 more: the copy to the device, as the image's memory may be reused once `compute()` returns (logged once) | 1 host to device |
| Decoder, `kNvcodec` | 1: the CUDA stream, after the frame's conversion into the output, before NVDEC's surface is unmapped | NV12 to the output format (or an NV12 copy) straight from NVDEC's surface into the output loan, on the GPU |
| Decoder, `kV4l2` | 3: polling the device queues (100 µs sleeps), the VIC's block-linear to pitch-linear conversion (`vpiStreamSync`), the CUDA stream after the conversion into the output | The VIC conversion; then as for `kNvcodec` |
| Decoder, access units in device memory | 1 more: the copy to the host, where the decoders read them (logged once) | 1 device to host |

The operators name their waits in their first log line. `VideoDecoder::decode()` and `flush()`
with a sink are the copy-free path the operator uses; the overloads that return a vector copy
each frame once more into memory of the decoder's, reused by the next call.

## Use it in your graph

```cmake
find_package(holoscan 5.1 REQUIRED CONFIG COMPONENTS core sensor_io)
find_package(holoscan-codec 1.0 REQUIRED CONFIG)
target_link_libraries(my_app PRIVATE holoscan::codec)
```

```cpp
#include <holoscan/codec/video_decoder_op.hpp>
#include <holoscan/codec/video_encoder_op.hpp>

namespace hc = holoscan::codec;

auto encoder = graph.op<hc::VideoEncoderOp>(
    "encoder", hc::VideoEncoderConfig{.settings = {.codec = hc::Codec::kH265, .bitrate = 6'000'000},
                                      .output_path = "camera.h265"});
auto decoder = graph.op<hc::VideoDecoderOp>("decoder", hc::VideoDecoderConfig{});
graph.add_flow(camera->image, encoder->image);
// Every access unit is needed to decode the next: never drop them.
graph.add_flow(encoder->bitstream, decoder->bitstream,
               {.queue_policy = holoscan::QueuePolicy::kBlocking, .queue_depth = 8U});
graph.add_flow(decoder->image, display->image);
// The decoder's images are in device memory: bind its output to a GPU when compiling.
compile_options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
    .operator_path = "decoder", .output_port = "image", .device = holoscan::DeviceId{0}});
```

A graph that must not lose a frame runs on one worker, `graph.partition("name").include_all()`
(see holoscan-messages' [Run a graph on one worker](../messages/README.md#run-a-graph-on-one-worker)): with a worker per operator, the encoder can
run while the decoder's lossless queue is full, and fail on the refused emit. In real time, drop
frames before the encoder, or hold the source back while too many frames are on their way, as the
[demo](../../applications/codec/) does; never drop access units.

Neither operator pins its input queue: the SDK sizes the decoder's output edge for the images one
`compute()` may emit (above). An operator after it that runs once per image, such as an encoder,
passes that burst on, one output per run, back to back: give its own lossless edges the same room.

The file is a raw Annex-B stream that `ffplay camera.h265` and most players open. Without a graph,
`VideoEncoder`, `VideoDecoder` and `convert_from_nv12()` in `<holoscan/codec/video_codec.hpp>` do
the same on images in device memory; `<holoscan/codec/bitstream.hpp>` reads NAL units, keyframes
and parameter sets from an Annex-B stream; and `<holoscan/codec/test_video.hpp>` renders the test
video and measures PSNR. `holoscan-codec_WITH_V4L2` tells whether the installed module has the
`kV4l2` backend.

## Requirements

- Holoscan SDK 5.1 (Core and Sensor I/O; Testing for the tests), CUDA 13, CMake 4.0 or later and a
  C++20 compiler.
- At run time, an NVIDIA driver with `libnvidia-encode` and `libnvcuvid` (R580 or newer, for
  CUDA 13), or Jetson Orin's V4L2 codec devices with VPI 4.
- At build time, the Video Codec SDK interface headers (downloaded, see above) and, for the `kV4l2`
  backend, VPI 4's headers (`vpi4-dev`, in the repository's CI image).

## Build, test and install

From the repository root, in the repository's CI image or with the requirements above:

```bash
cmake -S modules/codec -B build/codec -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/codec
ctest --test-dir build/codec --output-on-failure
cmake --install build/codec --prefix "$PWD/install"
```

| CMake option | Default | |
| --- | --- | --- |
| `HOLOSCAN_CODEC_WITH_V4L2` | `ON` | Build the `kV4l2` backend when VPI 4's headers are found |
| `HOLOSCAN_CODEC_NV_CODEC_HEADERS_DIR` | empty | A local nv-codec-headers `include/` folder instead of the download |
| `BUILD_TESTING` | `OFF` | Build the tests, when the module is built on its own |
| `HOLOSCAN_CODEC_BUILD_TESTING` | `OFF` | Build the tests inside another project |
| `CMAKE_CUDA_ARCHITECTURES` | `native` (`all-major` for the package) | GPUs to compile for, unless already set |

Another project can also build the module with `add_subdirectory()` or `FetchContent` and link
`holoscan::codec` without `find_package()`; it then builds none of its tests unless
`HOLOSCAN_CODEC_BUILD_TESTING` is `ON`.

The tests generate their own frames, apart from two short streams with B-frames from other
encoders in [`tests/data/`](tests/data/) and the real-data test. Those two streams
(`reordered.h264`, 53 KB, and `reordered.h265`, 87 KB) are the one exception to the repository's
rule against committed binary media: NVENC in this module never makes B-frames, and the CI image
has no other encoder, so the decoders' reordering could not be tested without them. They are
synthetic: the first 30 frames of the module's own test video at 320x240, encoded by FFmpeg's
libx264 and libx265, which `tests/data/make_reordered_streams.sh` remakes. Those that need hardware skip (exit 77) where
no backend can encode and decode, saying why; in CI (`HOLOSCAN_CI_PLATFORM` set) they fail
instead, and check that the lane's backend works: `kNvcodec` on x86_64 and Jetson Thor, `kV4l2`
on Jetson Orin.

| Test | Needs | Checks |
| --- | --- | --- |
| `codec_round_trip` | GPU with NVENC/NVDEC, or Jetson Orin | On every available backend, for H.264 and H.265: PSNR per rate-control setting (the table above); parameter sets on every keyframe and keyframes exactly every GOP; every frame back once, in order, with its pts, each one access unit after the next in low-latency mode; odd sizes cropped back; a size change in one decoder; access units before the first keyframe and empty ones; the smallest size; streams with B-frames, every frame in display order with its own pts; a stream that needs more decode surfaces than the one before it; a damaged access unit; frames handed to a sink without copies, an exception from the sink, and `end_stream()`; rejected settings |
| `codec_operators` | The same | Both operators through the SDK's operator test harness: every input encoding in host and device memory, headers, frame ids and pts carried, keyframes, the raw file, RGB8, BGRA8 and NV12 output, an odd size, a size change (a new stream, or refused), empty and undecodable access units, streams with B-frames (each image with its own header, also with every pts 0 on NVDEC; on Jetson Orin, warnings for every pts 0 and for low latency), `frames_per_stream` and `end_of_stream` (every held frame handed out), no capture time made up, a decoder's burst into a re-encoder on a default edge, images held for want of room (where the decoder hands frames out together: Jetson Orin), a backend that cannot run failing at startup, bad configuration |
| `codec_real_data` | The same, and `HOLOSCAN_TEST_DATA` | The local recordings' RGB frames (`stereo-camera/<recording>/index.csv` and `rgb/`): every frame back with its own pts, at a mean PSNR of 37 dB or more with H.264 VBR at 8 Mbit/s, 35.5 dB with H.265 at QP 25, and 33.5 dB with H.264 CBR at 2 Mbit/s (measured on the RTX 5090: 39.9 to 42.4, 38.1 to 39.3, and 36.3 to 38.5 dB). The bounds come from the author's own recordings, which are not published, each the lowest mean measured less a margin; other recordings may need others. Skipped when the variable is unset, as in CI |
| `codec_faults`, `codec_faults_hung_engine` | A GPU | The encoder, the decoder and both operators over fake backends: a timeout is a `DeviceTimeout` (`kTimeout` from the operators) and drops the session, a stop check ends a wait, a stopping run ends at once; images held for want of room keep their order and headers; with low latency, images out of presentation order are warned about; damaged and late frames stay counted across sessions; a hung engine fails the start-up check within seconds, saying so, and `kAuto` picks the other backend |
| `codec_host` | Nothing | The Annex-B reader on hand-made H.264 and H.265 streams, recovery point SEI messages, settings and their names, the test video and PSNR, the waits' deadline and stop check, the V4L2 decoder catching up after a slow frame; also built on its own from `tests/host/` by the hosted CI job |

[`tests/installed_consumer/`](tests/installed_consumer/) is a separate project that uses the
installed package: it runs a graph on one worker (test video frames, `VideoEncoderOp`,
`VideoDecoderOp`, a check) and passes when all ten frames come back in order with their headers.
Build it with the install prefix on `CMAKE_PREFIX_PATH` and run `ctest` there.

## Debian package

Inside the repository's CI image, with the module's folder as the Holoscan CLI project root:

```bash
holoscan --project-root modules/codec package holoscan-codec --language cpp \
  --pkg-generator DEB --local
```

This builds for every major GPU architecture and writes `holoscan-codec_1.0.0_<arch>.deb` to the
current directory. It installs to `/usr` and depends on `holoscan-core-cuda-13 (>= 5.1.0, << 5.2~)`,
so `apt install ./holoscan-codec_1.0.0_<arch>.deb` needs NVIDIA's CUDA repository; the codec
libraries come with the NVIDIA driver, and VPI with JetPack.

## Licenses

Apache-2.0. The Video Codec SDK interface headers the library is compiled against are MIT; the
few NVIDIA V4L2 extension ids it restates are BSD-3-Clause; both notices are in [NOTICE](NOTICE),
which is installed with the module. The libraries it loads at run time are NVIDIA's, under
NVIDIA's terms.
