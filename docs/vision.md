# The vision study

Small objects in high-resolution drone frames, detected well and then made fast on a GPU. The questions, in order:

1. Do slice-aided training and tiled (SAHI) inference find small objects that a whole-frame model misses, and what do they cost in time?
2. Does distillation from a bigger model, or a different augmentation pipeline, change accuracy by more than seed-to-seed noise?
3. What do pruning, FP16 and INT8 (post-training and quantisation-aware) cost in accuracy and buy in latency on TensorRT and ONNX Runtime, and which variant would ship?

Run it with `make vision-smoke` (every stage on a sliver of data, about half an hour with the downloads; it measures nothing) and then `make vision-study`. Both resume where they stopped; see [Running it](#running-it).

## Data

VisDrone2019-DET: 6,471 train, 548 val and 1,610 test-dev images from drones, 960x540 to 2000x1500 pixels, ten classes (pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor). Most objects are small: 60% of train and about 68% of val and test-dev objects are under 32x32 pixels, and the median object is 22 to 26 pixels on a side.

The three archives come from Ultralytics' mirror and are accepted only if each matches the SHA-256 in [`visdrone_manifest.json`](../src/edgeml/vision/visdrone_manifest.json). VisDrone allows academic use only, so it is downloaded at run time and never committed.

Parsing follows the annotation format and the official toolkit:

- category 0 is an ignored region; 1 to 10 are the classes; 11 ("others") belongs to no class and is never scored;
- 3 train boxes have zero width or height and are dropped (and counted); 34 train lines end in a stray comma and are read anyway.

| Role | Split | Used for |
|---|---|---|
| train | train | training, the tiles training is cut into, INT8 calibration |
| selection | val | every choice: inference mode, head, student, deployed variant; Ultralytics' best-epoch choice |
| test | test-dev | scored once, after every choice, in the `test` stage |

## Metrics

COCO-style AP over IoU 0.50:0.95, AP50, AP for small objects, AR at 500 detections, per class. [`evaluate.py`](../src/edgeml/vision/evaluate.py) reimplements pycocotools' `COCOeval` (greedy matching by score, ignored truth sorted last, 101 recall points, a precision envelope); a test checks its precision and recall tables against pycocotools to 1e-12. On top of COCO, two rules from VisDrone's toolkit:

- truth and detections with at least half their area inside ignored regions are dropped before matching (`dropObjectsInIgr.m`, transcribed index for index and tested against a line-by-line copy of the MATLAB);
- then each image's 500 highest-scoring detections are scored, all classes together, as `calcAccuracy.m` takes the first 500 lines of an image's results before splitting them by class. A whole frame never reaches 500, because the detector keeps at most 500 boxes per call; a tiled frame does, because every tile may return 500. Up to v0.3.0rc9 the cap counted 500 per class, as pycocotools does, which let tiled frames score more boxes than whole frames. Re-scoring the published run's saved detections with the per-image cap moved tiled AP by 0.02 to 0.11 points and whole-frame AP not at all, and changed no choice.

The official MATLAB toolkit computes VOC-style AP and averages classes weighted by how many images contain them, so its numbers are not comparable one to one with these, nor with the COCO-style figures most papers print.

Matching is done once per image; the 95% intervals come from resampling test-dev images (bootstrap), reweighting the matched detections rather than matching again. Differences between two rows use a paired bootstrap over the same resampled images.

Latency is per frame, from decoded pixels to final detections: letterboxing, every model call, NMS, tile merging, with the GPU synchronised before each clock reading. JPEG decoding is left out (a camera pipeline hands over decoded frames). Before timing, the first frames run once untimed, plus one frame of every other image size in the split: one image's tiles go in one batch, so each image size is its own input shape, and a backend's first call with a new shape (cuDNN's algorithm search, ONNX Runtime's memory plan) is a one-off cost a camera with a fixed resolution pays once. Then the scorer waits, for up to a minute, until less than 10% of the machine's CPU is busy, and records how busy the CPU was before and during the timed pass; the report names every run timed on a busy machine. In the smoke study, ONNX Runtime on the CPU timed ten times slower straight after the TensorRT builds than a minute later.

## What is compared

| Run | Model | Trained on | Why |
|---|---|---|---|
| `n-full-s0`, `-s1`, `-s2` | YOLO26n | whole frames at 640 | the usual baseline, three seeds for the noise floor |
| `n-full-default-aug` | YOLO26n | whole frames at 640 | Ultralytics' default Albumentations instead of [ours](../src/edgeml/vision/augment.py) |
| `n-tiles` | YOLO26n | 640x640 tiles at native resolution | slice-aided training: objects at the scale tiled inference shows them |
| `s-tiles` | YOLO26s | the same tiles | the teacher |
| `n-tiles-distilled` | YOLO26n | the same tiles | distilled from `s-tiles` with Ultralytics' feature distillation |
| `n-pruned` | the chosen student | the same tiles | 30% of channels removed, then fine-tuned |
| `n-qat` | the chosen student | the same tiles | a short INT8 quantisation-aware fine-tune |

All start from Ultralytics' COCO-pretrained YOLO26 checkpoints, pinned by hash. YOLO26 trains two heads together: a one-to-many head that needs NMS and a one-to-one head that does not; the study scores both and deploys the better one on val.

Inference modes (`config.MODES`): the whole frame letterboxed to 640 (`full-640`) or 1280 (`full-1280`); 640x640 tiles with 20% overlap, the same grid as SAHI's `get_slice_bboxes` (`tiles-640`); and tiles plus one whole-frame call for objects bigger than a tile (`tiles-640+full`). Tiles of a frame go through the model in one batched call and are merged with class-aware NMS at IoU 0.5.

## Compression

TensorRT 11 builds strongly typed networks only: its FP16 and INT8 builder flags and the INT8 calibrator are gone, so precision has to be written into the ONNX graph before the build.

- **FP16**: ModelOpt AutoCast, with the FP16 range itself as the limit for keeping a node in FP32; inputs and outputs stay FP32. AutoCast's record of intermediate shapes is dropped: it names every dimension it could not work out `unk`, ONNX Runtime reads one name as one size, and its CUDA provider then gave a (batch, 2, anchors) buffer to a (batch, 10, anchors) tensor. The runtimes infer shapes themselves.
- **INT8 post-training**: ModelOpt places Q/DQ nodes with ranges calibrated on 512 training tiles, letterboxed exactly as at inference. Four variants: entropy or max calibration, each with the head's output convolutions kept in FP16 or quantised too. Calibration runs on the CPU, where the ranges come out the same and ModelOpt's pinned onnxruntime-gpu cannot clash with torch's cuDNN.
- **INT8 quantisation-aware**: Ultralytics' QAT (ModelOpt fake quantisation, ranges calibrated once and held), three epochs at a low learning rate with mosaic off; the export carries the learned Q/DQ nodes. QAT needs CUDA: on a CPU, YOLO26's SPPF pools through `F.max_pool2d` instead of its `MaxPool2d` module, so that module's quantiser never sees data and the export refuses it.
- **Structured pruning**: Torch-Pruning removes 30% of the channels by group L2 magnitude, rounded to multiples of 8. Each C3k2 block's first convolution, whose output `chunk()` splits in two, is first replaced by two convolutions with the same weights (the output is unchanged), and the attention blocks and the head keep their widths. Removing channels makes every layer that reads them cheaper; zeroing individual weights would not.

One ONNX file per variant, with a dynamic batch, feeds ONNX Runtime (CPU, CUDA) and TensorRT. Engines are built for 640x640 inputs and batches of 1 to 16 (optimised for 8), so one engine runs a whole frame or all of its tiles. Every backend loads through Ultralytics' AutoBackend and receives the same letterboxed tensor; ONNX Runtime falling back to the CPU when CUDA was asked for is an error here, not a warning. Its CUDA provider links against cuRAND, which torch's CUDA 13 wheels no longer install: the gpu extra adds it, and Ultralytics' ONNX backend loads the pip-installed CUDA libraries before a session starts on the GPU.

The post-processing is shared as well. YOLO26 regresses each box's four side distances directly, and only anchors matched to an object learn them, so a weak anchor can put a box's right side left of its left side. Such a box covers nothing: it is removed before NMS and counted, and the report names every run where that happened. Ultralytics would report these boxes and SAHI drops them after its NMS. Ultralytics' NMS also gives up after 2 s plus 50 ms per image and returns no boxes for the rest of the batch; that limit is off here, so a slow CPU run cannot score empty images. A box with NaN or infinite sides is an overflow, not a weak anchor, and stops the run: clipping to the image would otherwise turn infinity into an image edge.

The deployed variant is the fastest on the GPU whose val AP is within 1.0 point of the FP32 PyTorch reference.

## Running it

```bash
uv sync --locked --all-extras   # the gpu extra: TensorRT 11 and ONNX Runtime's CUDA libraries
make check                      # lint, types, tests (the GPU tests skip without a GPU)
make check-gpu                  # TensorRT FP32, FP16 and INT8 on this machine's GPU
make vision-smoke               # every stage, a sliver of data: about half an hour
make vision-study               # the full study, resumable
```

The study writes to `runs/vision-<profile>/`: `stages/<stage>.json` records each finished stage with its git commit, configuration, library versions, GPU and driver; `train/` holds the Ultralytics runs; `variants/` the ONNX and engine files; `detections/` every scored run's detections, so scores and intervals can be recomputed without the GPU; `report.md` the tables. After an interruption, run the same command again: finished stages are skipped, a training run resumes from its last epoch, an engine is reused only if its header records the hash of the ONNX file it is built from, and scored runs load their saved detections. Engine files are written to a neighbour and renamed into place, so a power cut never leaves half of one. Starting with other settings in the same directory is refused.

Each training run trains in a process of its own. Ultralytics forks its data-loading workers from the training process (`WORKERS` for training and up to twice that for validation, capped by the CPU count and the number of validation batches, all alive for the whole run), and each worker comes to copy part of that process's memory; run after run in one process, the full study's second run took a 32 GB desktop to the end of its RAM and swap within 13 minutes. Measured on the full run, a full-frame run with 8 workers holds about 14 GiB. Tile runs hold more, because validation batches of 64 tiles stay loaded between passes, so the published runs from `n-tiles` on were started with `WORKERS=6`; the worker count changes which random augmentation each batch gets and nothing else.

The study also sets `oom_score_adj` 500, inherited by the workers, so that if the kernel's OOM killer runs, it ends the study before the desktop's programs and the study resumes later. That is a last resort, not a guard. During the full run, with swap already full, a burst from other programs took free memory from 5.4 to 0.4 GiB in 30 seconds: the desktop stalled for minutes and the kernel's OOM killer never ran, while Ubuntu's systemd-oomd, which picks its victim by memory pressure and ignores `oom_score_adj`, ended one container. What keeps a run safe is headroom: close containers and large browsers before starting, and keep several GiB free while it trains.

## On another GPU or a Jetson

An engine belongs to the GPU and the TensorRT version that built it. To deploy elsewhere, copy the ONNX files and build the engines on the target with the same profile (`engine.Profile`); FP16 and INT8 there come from the same graphs. A Jetson's TensorRT may be older than 11 (JetPack 6 ships 10.3), where strongly typed networks are an opt-in flag; `engine.build` refuses versions before 11 rather than build something else silently. The latencies here are the RTX 4060 Ti's and say nothing about a Jetson; only a run on the device does.
