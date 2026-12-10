# holoscan-yolo26

A Holoscan SDK 5 Module for end-to-end YOLO26 object detection and instance segmentation on the GPU.
`Yolo26DetectionOp` takes an image and emits the objects in it as GPU tensors: boxes in the image's
own pixels, a score and a class for each, and their count. Inside, a CUDA kernel letterboxes the
image into the model's input, the SDK's TensorRT inference library (HoloInfer) runs the model, and a
second kernel turns its output into detections. YOLO26 needs no non-maximum suppression, so nothing
else runs. `Yolo26SegmentationOp` does the same with a YOLO26 segmentation model (YOLO26n-seg and
its larger siblings), and also emits each detection's mask at the image's size, one per detection
and as a label image. `Yolo26OverlayOp` and `Yolo26SegmentationOverlayOp` turn them into HoloViz
layers. The [YOLO26 Detection demo](../../applications/yolo26_detection/) runs them end to end.

> **The model is AGPL-3.0, and it is not part of this module.** YOLO26 weights and the Ultralytics
> software that exports them are licensed under the
> [GNU Affero General Public License v3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)
> (or an Ultralytics Enterprise License). This module is Apache-2.0 and contains no Ultralytics code
> or weights. [`tools/prepare_model.py`](tools/prepare_model.py) downloads pinned weights and
> exports them with an Ultralytics tool that you install separately, on your machine (see
> "Prepare the model" below). The terms that apply to using and distributing the model, and anything
> built with it, are yours to review. The tests need neither: they use stand-in models, one for
> detection and one for segmentation, that the module writes itself.

| | |
| --- | --- |
| CMake package | `find_package(holoscan-yolo26 1.1 [COMPONENTS overlay])` |
| Targets | `holoscan::yolo26`, `holoscan::yolo26_overlay` |
| Headers | `<holoscan/yolo26/...>` |
| C++ namespace | `holoscan::yolo26` |
| Debian package | `holoscan-yolo26` |
| Model tool | `tools/prepare_model.py`, installed as `share/holoscan-yolo26/prepare_model.py` |
| Platforms | x86_64; aarch64 (Jetson Thor and Jetson Orin, JetPack 7.2) |

## Operators

### `Yolo26DetectionOp`

| Port | Direction | Type |
| --- | --- | --- |
| `image` | in | `holoscan::schema::ImageT`: RGB8, BGR8, RGBA8 or BGRA8, uint8 `[H, W, C]`, pixels packed within each row; GPU memory on device 0, or host or pinned memory |
| `boxes` | out | `holoscan::Tensor`: float32 `[max_detections, 4]`, `x1, y1, x2, y2` in image pixels; GPU memory |
| `scores` | out | `holoscan::Tensor`: float32 `[max_detections]`; GPU memory |
| `class_ids` | out | `holoscan::Tensor`: int32 `[max_detections]`; GPU memory |
| `count` | out | `holoscan::Tensor`: int32 `[1]`, the detections in this image; GPU memory |

Slots from `count` on are zero. All four outputs carry the image's capture time and frame id. They
go out one after another: should one fail to go out, those before it have been delivered alone and
`compute()` returns the error, which fails the run. Pair them by capture time, with an `OnAligned`
contract, as `Yolo26OverlayOp` does. For a live source, connect the operator with drop-oldest edges
(see [Lossless or real time](#lossless-or-real-time)). Images may change size from frame to frame;
images in host memory are copied to the GPU through a staging buffer that grows with the largest
one. The frames share the model's buffers, and the runtime may give each one another CUDA stream, so
each frame's stream waits on a CUDA event that the previous frame recorded.

Each operator takes its config at construction and keeps it for the graph's life; there are no
parameters to change while it runs, and no Python bindings.

| `Yolo26DetectionConfig` | Default | Meaning |
| --- | --- | --- |
| `model` | none | An `.onnx` end-to-end YOLO26 export, or a TensorRT engine built for this GPU |
| `input_size` | `640` | The model's input side `S`, a multiple of 32 in 32..4096 |
| `score_threshold` | `0.25` | Minimum score, in `[0, 1]` |
| `max_detections` | `300` | Capacity of the outputs; further detections are dropped, the lowest scores first, with a warning once per run |
| `num_classes` | `80` | The model's classes; rows with another class value are dropped |
| `pad_value` | `114` | The letterbox border's gray level |
| `fp16` | `false` | Build the engine with FP16 kernels allowed |
| `cuda_graphs` | `true` | Let HoloInfer replay the inference as a CUDA graph |
| `build_workspace_bytes` | 1 GiB | TensorRT's workspace limit while it builds the engine |

Given an ONNX file, HoloInfer builds a TensorRT engine and caches it beside the file, named after
the GPU, the TensorRT version and the settings, so later runs load it in seconds. The first build of
YOLO26n took 10 to 30 s on an RTX 5090. The cache is not keyed on the file's contents: after
exporting a model again to the same name, delete its `<name>.*.engine.*` files (`prepare_model.py`
does). `start()` fails, naming the problem, when the model does not take `[1, 3, S, S]` or give
`[1, N, 6]` float32.

**Call `holoscan::yolo26::prepare_engine(config)` before running the graph.** It builds and caches
the engine of an `.onnx` model. Some TensorRT releases (10.13 among them) change the SIGINT and
SIGTERM handlers while they build an engine, and the SDK's managed signal handling accepts that only
before a run starts. `start()` then loads the cached engine; without `prepare_engine()` it builds the
engine itself. TensorRT also starts threads of its own, after which the SDK no longer takes over
SIGINT and SIGTERM by itself (`RUNTIME_MANAGED_SIGNAL_DOMAIN_REQUIRED`): create the process's
`holoscan::ManagedShutdownSignals` at the start of `main()`, while it is the only thread, and keep it
until the run ends, as below.

The operator uses HoloInfer directly rather than the SDK's `InferenceOp`, which emits its outputs
with its own activation time and no frame id: the decode needs each image's letterbox, and every
output must keep the image's capture time.

### `Yolo26SegmentationOp`

| Port | Direction | Type |
| --- | --- | --- |
| `image` | in | As `Yolo26DetectionOp`'s, at most `max_image_width` x `max_image_height` |
| `boxes`, `scores`, `class_ids`, `count` | out | As `Yolo26DetectionOp`'s, `max_detections` long |
| `masks` | out | `holoscan::Tensor`: uint8 `[max_detections, H, W]`, the image's size; per detection, 1 where its mask covers the pixel and 0 elsewhere; all 0 from `count` on; GPU memory |
| `label_image` | out | `holoscan::Tensor`: int32 `[H, W]`; 0 where no mask covers the pixel, otherwise 1 + the index of the best detection whose mask does (masks overlap; this gives each pixel to one instance); GPU memory |

The six outputs carry the image's capture time and frame id and go out as `Yolo26DetectionOp`'s do;
pair them with `OnAligned`, and connect a live source with drop-oldest edges. Its model, engine
cache, `prepare_engine(const Yolo26SegmentationConfig&)` and threading are as above.

| `Yolo26SegmentationConfig` | Default | Meaning |
| --- | --- | --- |
| `model` | none | An `.onnx` end-to-end YOLO26 segmentation export, or a TensorRT engine built for this GPU |
| `input_size`, `score_threshold`, `num_classes`, `pad_value`, `fp16`, `cuda_graphs`, `build_workspace_bytes` | as `Yolo26DetectionConfig` | |
| `max_detections` | `32` | Capacity of the outputs, 1..1024: the masks per image; further detections are dropped, the lowest scores first, with a warning once per run |
| `mask_threshold` | `0.5` | A pixel belongs to an instance when its mask probability exceeds this, in `(0, 1)`; Ultralytics uses 0.5 |
| `max_image_width`, `max_image_height` | `1920`, `1080` | The largest image, which sizes the `masks` and `label_image` outputs. A larger image is an error, which fails the run: size them for the largest image the source gives |

The `masks` output holds `max_detections x max_image_width x max_image_height` bytes per frame,
66 MB for 32 detections at 1920x1080, and the runtime keeps a few in its pool; the label image
holds 4 bytes a pixel. The operator refuses a config whose masks would exceed 1 GiB a frame
(`kMaxMasksBytes`), and also holds, for the run, `max_detections x h x w` float32 mask logits at
the prototypes' size `h x w` (160x160 for a 640 model, 6.6 MB for 32 detections), likewise at most
1 GiB. `start()` logs all three sizes. Size `max_detections` and the largest image to what the
application needs. `start()` fails, naming the problem, when the model does not take
`[1, 3, S, S]` or give `[1, N, 6 + M]` rows and `[1, M, h, w]` prototypes in float32, with `M` at
most 64 and each prototype side at most 4096 (YOLO26 exports give `S/4 x S/4`); a detection model
given to it, or a segmentation model given to `Yolo26DetectionOp`, is refused with what each
operator needs.

`validate_config()` and `prepare_engine()` are overloaded for both configs. Pass them a named
config (`Yolo26SegmentationConfig{...}` or a variable): a bare braced list such as
`{.model = path}` fits both and does not compile when both headers are included.

### `Yolo26OverlayOp`

| Port | Direction | Type |
| --- | --- | --- |
| `boxes`, `scores`, `class_ids`, `count` | in | `Yolo26DetectionOp`'s outputs, in GPU or host memory |
| `labels` | out | `holoscan::Tensor`: a HoloViz text layer; per detection, a dark shadow and a `<class> 0.87` label above its box, in its class's color |
| `overlay` | out | `holoscan::schema::ImageT`: a HoloViz RGBA8 image layer; the boxes, 2 px wide in a color per class, on a transparent background |

`Yolo26OverlayConfig` gives the image's size, the detector's `max_detections` and the class
names (ids without one show as `class N`). The overlay emits the labels first and then the boxes,
both stamped with the frame's capture time, so a HoloViz `FrameTrigger` on the boxes layer draws
each frame's labels and boxes together over the image they came from. Keep at least four images
queued on the HoloViz image edge, so that the frame's image is still there when its detections
arrive; the demo shows the full wiring.

### `Yolo26SegmentationOverlayOp`

| Port | Direction | Type |
| --- | --- | --- |
| `boxes`, `scores`, `class_ids`, `count`, `label_image` | in | `Yolo26SegmentationOp`'s outputs, in GPU or host memory; the label image of the configured size |
| `labels` | out | As `Yolo26OverlayOp`'s |
| `overlay` | out | `holoscan::schema::ImageT`: a HoloViz RGBA8 image layer; each instance's pixels in its class's color at `mask_alpha` opacity, the boxes opaque over them, transparent elsewhere |

`Yolo26SegmentationOverlayConfig` is `Yolo26OverlayConfig`'s fields (its `max_detections` the
segmenter's, 32 by default) and `mask_alpha`, the masks' opacity (110 of 255 by default). It is
wired as `Yolo26OverlayOp` is, with the label image as a fifth input. It copies the label image to
the host each frame (4 bytes a pixel) and colors it there, as the overlay draws on the host.

## What it computes

The model takes a square `S x S` input. An image of `W x H` pixels is scaled by
`r = min(S / W, S / H)` to `round(W * r) x round(H * r)` (rounded half to even), centered, and the
rest is filled with gray 114; where the padding is odd, the extra pixel goes on the right or the
bottom. This is the geometry of the Ultralytics predictor, so boxes map back to the image as they do
there. Each input pixel is a bilinear sample of the image with pixel centers aligned and edges
clamped, as OpenCV's `INTER_LINEAR` computes it, in RGB order and divided by 255, written as float32
`[1, 3, S, S]` planes. Alpha is ignored.

An end-to-end YOLO26 export gives `[1, N, 6]` rows of `[x1, y1, x2, y2, score, class]` in input
pixels, best first (`N` = 300). The decode keeps a row when its score is finite and at least the
threshold, its class value rounds to a class below `num_classes`, and its box, mapped back as
`x = (u - pad_left) / r`, `y = (v - pad_top) / r` and clamped to `[0, W] x [0, H]`, still has a
positive width and height. Kept rows keep their order, up to `max_detections`.

On the COCO image the demo's tests use, the detections match those of Ultralytics' own predictor
running the same ONNX file with ONNX Runtime to within 0.002 in score and 0.1 pixel in each box
edge.

A segmentation export gives two outputs: rows of `[x1, y1, x2, y2, score, class, c_0 .. c_M-1]`,
the six detection fields and `M` = 32 mask coefficients, and `M` prototype masks of
`S/4 x S/4`. The decode keeps rows as above and copies each kept row's coefficients to its slot. A
mask kernel then computes each detection's mask logits, its coefficients times the prototypes,
at the prototypes' resolution, and for each image pixel `(x, y)` inside the detection's box
(`x1 <= x < x2`, `y1 <= y < y2`) samples them at the pixel's center as the letterbox placed it,
`u = pad_left + (x + 0.5) * resized_width / W` (`v` likewise), at prototype coordinate
`u * (S/4) / S - 0.5`, bilinearly with the edges clamped, as PyTorch's `interpolate` without
`align_corners` does. The pixel belongs to the detection when the sample exceeds
`log(t / (1 - t))` for the mask threshold `t` (0 for 0.5). This is Ultralytics' `retina_masks`
decode, upsampled straight to the image rather than to the input and then to the image. The label
image gives each pixel to the first, best-scoring, detection whose mask covers it.

On the same COCO image, YOLO26n-seg's five instances (two cats, two remotes and the couch) match
Ultralytics' predictor's, with or without `retina_masks`: boxes by an IoU of at least 0.9996 and
masks by at least 0.9999, at most 12 of 183,211 pixels apart. With an FP16 engine, masks still
overlap Ultralytics' FP32 ones by at least 0.996.

## Use it in your graph

```cmake
find_package(holoscan 5.1 REQUIRED CONFIG COMPONENTS core sensor_io)
find_package(holoscan-yolo26 1.1 REQUIRED CONFIG)
target_link_libraries(my_app PRIVATE holoscan::yolo26)   # add holoscan::yolo26_overlay for the overlay
```

```cpp
#include <holoscan/core/managed_shutdown_signals.hpp>
#include <holoscan/yolo26/yolo26_detection_op.hpp>

namespace y26 = holoscan::yolo26;

// First thing in main(), while it is the only thread. It fails when another thread already
// runs (under some profilers and sanitizers, say); the run then leaves the signals to you.
auto signals = holoscan::ManagedShutdownSignals::create();

const y26::Yolo26DetectionConfig config{.model = "/data/yolo26n.onnx",
                                        .score_threshold = 0.4F,
                                        .max_detections = 100};
auto detector = graph.op<y26::Yolo26DetectionOp>("detector", config);
graph.add_flow(camera->image, detector->image);      // Output<holoscan::schema::ImageT>
graph.add_flow(detector->boxes, consumer->boxes);    // Input<holoscan::Tensor>, and so on

// The outputs are in GPU memory: bind their device when compiling.
holoscan::CompileOptions options;
for (const char* port : {"boxes", "scores", "class_ids", "count"}) {
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "detector", .output_port = port, .device = holoscan::DeviceId{0}});
}
graph.partition("my_app").include_all();   // A lossless graph on one worker: see below.
const auto plan = holoscan::compile(graph, std::move(options));
y26::prepare_engine(config);   // Before the run: see above.
const int status = signals ? holoscan::run(plan)   // Adopts `signals`.
                           : holoscan::run(plan, holoscan::RunSignalPolicy::kCallerManaged);
```

SIGINT and SIGTERM reach the run once it starts, so a Ctrl+C during the first engine build takes
effect when the build is done.

Segmentation is the same, with `Yolo26SegmentationOp`, its config, and two more GPU outputs to
bind and connect:

```cpp
#include <holoscan/yolo26/yolo26_segmentation_op.hpp>

const y26::Yolo26SegmentationConfig config{.model = "/data/yolo26n-seg.onnx",
                                           .max_detections = 16,
                                           .max_image_width = 1280,
                                           .max_image_height = 720};
auto segmenter = graph.op<y26::Yolo26SegmentationOp>("segmenter", config);
graph.add_flow(segmenter->masks, consumer->masks);              // uint8 [16, H, W]
graph.add_flow(segmenter->label_image, consumer->label_image);  // int32 [H, W]
// ... boxes, scores, class_ids and count as above; bind all six to device 0.
```

### Lossless or real time

`add_flow()` without options gives a blocking edge: every image is detected and every output
delivered, in order, at the queue depth the input declares (two). A blocking edge does not wait
for room, though. The SDK runs each partition of a graph on a worker of its own, and across
workers a producer keeps running while its consumer's queue is full: `emit()` then returns
`kBackpressured` with nothing delivered, or an allocation `kResourceExhausted`, and the operator
cannot send that frame's outputs again, so the run fails. A lossless graph therefore runs on one
worker, one operator at a time, as
[holoscan-messages](../messages/README.md#run-a-graph-on-one-worker) explains, and paces its source
to what its consumers keep up with, as the demo's lossless modes do with one frame in flight:

```cpp
graph.partition("my_app").include_all();   // Every operator of the graph, on one worker.
```

`plan.scheduler_plan().worker_count` says how many workers a compiled plan has. A source should
treat both errors as backpressure and send the same frame again on its next tick.

For a live source, such as a camera, connect the operator's input and every output as a depth-1
drop-oldest edge instead. A full queue then drops its oldest sample rather than refusing the new
one: the operator never waits for, and is never refused by, a slower consumer, a camera faster
than the operator makes it take the newest frame, and a slow consumer finds the newest detections
waiting when it is done.

```cpp
#include <holoscan/core/connection_options.hpp>

const holoscan::ConnectionOptions newest{.queue_policy = holoscan::QueuePolicy::kDropOldest,
                                         .queue_depth = 1U};
graph.add_flow(camera->image, detector->image, newest);
graph.add_flow(detector->boxes, consumer->boxes, newest);
graph.add_flow(detector->scores, consumer->scores, newest);
graph.add_flow(detector->class_ids, consumer->class_ids, newest);
graph.add_flow(detector->count, consumer->count, newest);
```

A consumer that pairs the detections with their image by capture time, as `OnAligned` does, takes
the image over a deeper drop-oldest edge, so that the image is still queued when its detections
arrive, a detector's latency later; the demo keeps four frames. Such a live graph, which loses
frames rather than waits, is better left to the automatic partitioning, so that its stages overlap.

The kernels need no Holoscan graph: `<holoscan/yolo26/kernels.hpp>` has `launch_letterbox()`,
`launch_decode()`, `launch_segmentation_decode()` and `launch_masks()`, and
`<holoscan/yolo26/letterbox.hpp>` the letterbox geometry, which needs no CUDA either. For tests,
`<holoscan/yolo26/stub_model.hpp>` writes the two stand-in models, ONNX networks with the tensors of
end-to-end YOLO26 and YOLO26-seg exports that "detect" (and segment) red (class 0) and blue (class

1) regions, and `<holoscan/yolo26/synthetic_scene.hpp>` renders frames with a red and a blue
rectangle and checks detections against them.

## Prepare the model

`Yolo26DetectionOp` needs YOLO26 exported to ONNX with its end-to-end head, and
`Yolo26SegmentationOp` YOLO26-seg likewise. `prepare_model.py` downloads the pinned `yolo26n.pt`
(with `--task segment`, `yolo26n-seg.pt`) from the Ultralytics release
[v8.4.0](https://github.com/ultralytics/assets/releases/tag/v8.4.0) and checks its SHA-256 digest,
exports it with the Ultralytics `yolo` command (`format=onnx nms=False`), checks the export's input
and outputs for the task's operator, and writes `yolo26n.onnx` and `yolo26n.labels.txt` (or
`yolo26n-seg.onnx` and `yolo26n-seg.labels.txt`). It also downloads, and checks, the
COCO validation image `000000039769.jpg`, which the demo uses and which is subject to the COCO terms
of use (the Terms of Use page at [cocodataset.org](https://cocodataset.org/)), into `images/`;
`--no-samples` skips it. The script only runs the `yolo` command; it does not import Ultralytics.

Installing `ultralytics` runs code from the Python package index, and its version and dependencies
are not pinned by this repository. Install it in its own virtual environment, not the one that holds
the repository's tools, and review what it pulls in. The script runs the exporter with
`YOLO_AUTOINSTALL=false`, so the exporter installs no further packages on its own; install the ONNX
packages it needs with it. Tested with `ultralytics` 8.4.190:

```bash
python3 -m venv ~/ultralytics-venv
~/ultralytics-venv/bin/pip install ultralytics onnx onnxslim onnxruntime
python3 modules/yolo26/tools/prepare_model.py --output data/yolo26_detection \
  --yolo ~/ultralytics-venv/bin/yolo
python3 modules/yolo26/tools/prepare_model.py --output data/yolo26_detection --task segment \
  --yolo ~/ultralytics-venv/bin/yolo
```

The real-model tests, here and in the demo, look for the models in
`$HOLOSCAN_TEST_DATA/yolo26_detection`: prepare them there with
`--output "$HOLOSCAN_TEST_DATA/yolo26_detection"`, or copy the folder above there.

From the installed module, run `/usr/share/holoscan-yolo26/prepare_model.py` (or
`<prefix>/share/holoscan-yolo26/prepare_model.py`); CMake projects find its path in
`holoscan-yolo26_PREPARE_MODEL`. Pass `--model yolo26s` (or `m`, `l`, `x`; `yolo26s-seg` and so
on to segment, which implies `--task segment`) for a larger pinned model,
`--weights your_model.pt` to export your own trained weights instead (without a digest to check),
`--imgsz` for another input size, and `--force` to export again over an existing model.

## Security

Treat a model file as trusted input. The operator hands the file it is given to TensorRT, which
parses an ONNX model or deserializes an engine; load only models and engines that you exported or
built yourself, or otherwise trust. The model files come from a third-party exporter, Ultralytics, which
you install from the Python package index outside this repository's pinned tools: install it in an
isolated environment, as above, and review what it installs.

## Requirements

- Holoscan SDK 5.1 (Core, Sensor I/O and Inference, which brings HoloInfer and TensorRT 10;
  Visualization for the overlay; Testing for the tests), CUDA 13, CMake 4.0 or later and a C++20
  compiler.
- For the model only: Python 3.12 or later and, in a separate environment, the `ultralytics`
  package and its ONNX exporter's dependencies.

## Build, test and install

From the repository root, in the repository's CI image or with the requirements above:

```bash
cmake -S modules/yolo26 -B build/yolo26 -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/yolo26
ctest --test-dir build/yolo26 --output-on-failure
cmake --install build/yolo26 --prefix "$PWD/install"
```

| CMake option | Default | |
| --- | --- | --- |
| `HOLOSCAN_YOLO26_BUILD_OVERLAY` | `ON`; from the repository root, `OFF` unless `Yolo26OverlayOp` or `Yolo26SegmentationOverlayOp` is asked for | Build `holoscan::yolo26_overlay`, both overlays (needs Holoscan Visualization) |
| `HOLOSCAN_YOLO26_SEG_MODEL` | empty: `$HOLOSCAN_TEST_DATA/yolo26_detection/yolo26n-seg.onnx` when the test runs | The real segmentation model for `yolo26_segmentation_real`, which is skipped without it, or without `HOLOSCAN_TEST_DATA` when this is empty |
| `BUILD_TESTING` | `OFF` | Build the tests, when the module is the top-level project |
| `HOLOSCAN_YOLO26_BUILD_TESTING` | `OFF` | Build the tests when another project includes the module (`add_subdirectory()`, `FetchContent`); its `BUILD_TESTING` and `include(CTest)` do not |
| `CMAKE_CUDA_ARCHITECTURES` | `native` (`all-major` for the package) | GPUs to compile for |

The tests need no download: the stub models stand in for YOLO26 and YOLO26-seg, except
`yolo26_segmentation_real`, which is skipped unless the real model has been prepared.

| Test | Needs | Checks |
| --- | --- | --- |
| `yolo26_letterbox` | GPU | The letterbox kernel against a host evaluation, bit for bit, for every encoding, with padded rows, downscaling and upscaling; pixel centers aligned, channels in RGB order, the padding in place and alpha ignored |
| `yolo26_decode` | GPU | The decode kernel against a host decode: the threshold and its boundary, invalid and non-finite classes, scores and corners, clamping, order, capacity, the count and the zeroed slots, inputs larger than one block, and letterboxes padded on either axis |
| `yolo26_operators` | GPU | Both operators through the SDK's operator test harness, with the stub model and TensorRT: every encoding, from GPU, host and pinned memory, wide, tall and small images, input sizes of 640 and 320, changing image sizes, mislabeled channels (which swap the classes), the threshold and the capacity, provenance on every output, unusable images, settings and models; the same outputs, byte for byte, with and without CUDA graphs; the overlay's boxes, labels and their position, and a clear overlay without detections |
| `yolo26_masks` | GPU | The segmentation decode against the detection decode of the same rows, with each slot's coefficients; the mask kernels against a host decode of their definition (prototypes times coefficients, upsampled through the letterbox, cropped and thresholded), mask for mask and label for label, for random smooth prototypes, coefficients and boxes on wide, tall, odd and upscaled images, other thresholds, mask counts and more boxes than one block stages at a time; the letterbox inversion on its own (a rectangle of input pixels comes back to the image); overlapping masks and the label image; empty and over-full counts; either output alone; rejected arguments |
| `yolo26_segmentation_operator` | GPU | `Yolo26SegmentationOp` through the operator test harness with the stub segmentation model: every encoding, from GPU, host and pinned memory, wide, tall, odd, upscaled and changing images, input sizes 640 and 320; identical outputs with and without CUDA graphs; the detections against the scene, each mask against its rectangle (IoU at least 0.9, every pixel right beyond the prototypes' resolution from an edge), masks inside their boxes, empty past the count, the label image against the masks, provenance on all six outputs; the score and mask thresholds and the capacity; images too large, models given to the wrong operator or for another input size, unusable settings, masks over 1 GiB a frame; `Yolo26SegmentationOverlayOp`'s fills, boxes and labels |
| `yolo26_segmentation_real` | GPU, the real model in `$HOLOSCAN_TEST_DATA` | YOLO26n-seg on four rendered stop signs (COCO class 11) of several sizes, in wide and tall images: each found, with a score of at least 0.5, and its mask overlapping the octagon by an IoU of at least 0.9 (0.979 to 0.987 measured, as Ultralytics' own 0.977 to 0.990). Skipped unless the model exists |
| `yolo26_host` | Nothing | The letterbox geometry for wide and tall images, even and odd padding, half-to-even rounding and tiny and huge images; the stub model files; the synthetic scenes and the truth matching |
| `yolo26_prepare_model` | Python | `prepare_model.py` without Ultralytics or the network: reading and checking detection and segmentation exports, the task the model implies, checksums, a failed or missing exporter, and reuse of prepared files |

`yolo26_host` and `yolo26_prepare_model` are also a project of their own in
[`tests/host/`](tests/host/), which the hosted CI job builds and runs.
[`tests/installed_consumer/`](tests/installed_consumer/) is a separate project that uses the
installed package: small lossless graphs, each on one worker, that run `Yolo26DetectionOp` and
`Yolo26SegmentationOp` with the stub models on synthetic frames and check every frame's
detections (and masks and label image), with both overlays when the package has them; the same
detection graph built from only the 1.0 API, so that 1.0 code keeps building and running; and a
run of the installed `prepare_model.py`. Build it with the install prefix on `CMAKE_PREFIX_PATH`
and run `ctest` there.

## Debian package

Inside the repository's CI image, with the module's folder as the Holoscan CLI project root:

```bash
holoscan --project-root modules/yolo26 package holoscan-yolo26 --language cpp \
  --pkg-generator DEB --local
```

`--language cpp` selects the module rather than its package entry, which has the same name. This
builds for every major GPU architecture and writes `holoscan-yolo26_1.1.0_<arch>.deb` to the current
directory. It installs to `/usr` and depends on `holoscan-core-cuda-13`, `libholoscan-inference-dev-cuda-13` and, with the overlay, `libholoscan-visualization-dev-cuda-13` `(>= 5.1.0, << 5.2~)`, so
`apt install ./holoscan-yolo26_1.1.0_<arch>.deb` needs NVIDIA's CUDA repository. It holds no model.

## Performance

On an RTX 5090 (shared with another process) with SDK 5.0.0, CUDA 13.2 and
TensorRT 10.16, for YOLO26n at 640 on the 640x480 COCO image, the GPU work per frame is a median
of:

| Stage | FP32 engine | FP16 engine |
| --- | --- | --- |
| Letterbox kernel | 2.4 µs | 2.4 µs |
| TensorRT, 210 to 216 kernels | 706 µs | 386 µs |
| Decode kernel | 1.7 µs | 1.7 µs |
| Letterbox start to decode end | 754 µs | 442 µs |

Measured with Nsight Systems over 300 frames of the demo, tracing CUDA graph nodes; the demo's
README has the command and the latency from capture to detections on the host.

Segmentation costs little more. On the same RTX 5090, again shared with another process, YOLO26n
against YOLO26n-seg at 640 on the same image (five instances found), median of 280 frames:

| GPU work per frame | Detection, FP32 | Segmentation, FP32 | Detection, FP16 | Segmentation, FP16 |
| --- | --- | --- | --- | --- |
| TensorRT | 748 µs | 936 µs | 428 µs | 487 µs |
| Decode kernel | 2.2 µs | 4.7 µs | 2.2 µs | 4.8 µs |
| Mask kernels | | 9.2 µs | | 9.2 µs |
| Letterbox start to last kernel end | 875 µs | 962 µs | 553 µs | 590 µs |

The demo's README has the latency from capture to results on the host for both. The mask kernels'
time grows with the image's pixels times the detections, and the masks
output's size with `max_detections`.

The operator's code was validated, before it became this module, with SDK 5.0.0 on an RTX 5090
(CUDA 13.2, TensorRT 10.16) and on Jetson Thor (JetPack 7, CUDA 13.0, TensorRT 10.15), where the real model's FP32 and FP16 engines give the
same detections as on x86_64.

## Licenses

Apache-2.0. The YOLO26 model is not covered by it; see the note at the top and [NOTICE](NOTICE).
HoloInfer and the rest of the SDK are Apache-2.0; TensorRT and CUDA are under NVIDIA's own terms.
The library compiles in CUB (BSD-3-Clause), NVIDIA's CUDA primitives library, for its decode
kernels; NOTICE carries its license.
