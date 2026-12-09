"""Settings of the vision study, and its two profiles. Plain data, no imports beyond contracts."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from edgeml.vision.contracts import VisionError


@dataclass(frozen=True)
class SliceSettings:
    """How training tiles are cut from full-resolution frames."""

    tile: int = 640
    overlap: float = 0.2
    # A box cut by the tile edge is kept if at least this share of it is inside.
    min_visible: float = 0.5
    # Share of object-free tiles kept as background examples.
    keep_background: float = 0.5


@dataclass(frozen=True)
class DetectorSettings:
    imgsz: int = 640
    # Low enough to keep the whole precision-recall curve, which AP integrates over.
    conf: float = 0.001
    iou: float = 0.7  # NMS inside one model call: Ultralytics' validation default
    max_det: int = 500  # per call; VisDrone's toolkit scores up to 500 boxes per image
    max_batch: int = 16  # images per call; TensorRT engines here are built for 1..16
    half: bool = False  # FP16 PyTorch inference
    # YOLO26 has two heads trained together: one-to-many, which needs NMS, and one-to-one,
    # which does not. A checkpoint runs either; an exported file holds the one it was given.
    end2end: bool = False


@dataclass(frozen=True)
class Mode:
    """How a frame is fed to the model."""

    name: str
    frame_imgsz: int = 640  # model input side for a whole-frame call
    tile: int | None = None  # None: the whole frame in one call
    overlap: float = 0.2
    full_frame: bool = (
        False  # with tiles: also one whole-frame call, for objects bigger than a tile
    )
    merge_iou: float = 0.5  # class-aware NMS across tiles and the whole-frame call

    def __post_init__(self) -> None:
        if self.tile is None and self.full_frame:
            raise VisionError(f"{self.name}: full_frame only adds to a tiled mode")


MODES: dict[str, Mode] = {
    "full-640": Mode("full-640"),
    "full-1280": Mode("full-1280", frame_imgsz=1280),
    "tiles-640": Mode("tiles-640", tile=640),
    "tiles-640+full": Mode("tiles-640+full", tile=640, full_frame=True),
}


@dataclass(frozen=True)
class Fit:
    """One training run's length and optimiser settings; the rest are Ultralytics' defaults."""

    epochs: int
    batch: int = 32
    imgsz: int = 640
    lr0: float | None = None
    warmup_epochs: float | None = None
    close_mosaic: int = 10


@dataclass(frozen=True)
class StudyConfig:
    profile: str = "full"
    device: str = "0"
    workers: int = 8
    fraction: float = 1.0  # share of training images used; smoke runs use a sliver
    seeds: tuple[int, ...] = (0, 1, 2)  # the full-frame baseline, for the seed-to-seed spread
    full: Fit = field(default_factory=lambda: Fit(epochs=50))
    tiles: Fit = field(default_factory=lambda: Fit(epochs=20))
    teacher: Fit = field(default_factory=lambda: Fit(epochs=20))
    pruned: Fit = field(default_factory=lambda: Fit(epochs=10, close_mosaic=3))
    # A short, low learning-rate fine-tune with mosaic off: QAT adapts weights to fixed ranges.
    qat: Fit = field(
        default_factory=lambda: Fit(epochs=3, lr0=1e-4, warmup_epochs=0.0, close_mosaic=3)
    )
    prune_ratio: float = 0.3
    slices: SliceSettings = field(default_factory=SliceSettings)
    detector: DetectorSettings = field(default_factory=DetectorSettings)
    val_images: int | None = None  # None: every image of the split
    test_images: int | None = None
    sahi_images: int = 100  # val images for the SAHI reference comparison
    calibration_tiles: int = 512  # TensorRT's guidance for INT8 calibration is about 500
    bootstrap: int = 1000
    warmup: int = 10  # frames run untimed before timing
    # A compressed variant may ship if its val AP is at most this many points below FP32's.
    deploy_tolerance_ap: float = 1.0
    engine_batches: tuple[int, int, int] = (1, 8, 16)

    def __post_init__(self) -> None:
        if not 0 < self.fraction <= 1:
            raise VisionError(f"fraction must be in (0, 1], got {self.fraction}")
        if not 0 < self.prune_ratio < 1:
            raise VisionError(f"prune_ratio must be in (0, 1), got {self.prune_ratio}")
        if self.engine_batches[2] < self.detector.max_batch:
            raise VisionError("engines must accept the detector's largest batch")


def smoke(device: str, workers: int) -> StudyConfig:
    """Every stage on a sliver of the data with one epoch: proves the pipeline, measures nothing."""
    one = Fit(epochs=1, batch=8, close_mosaic=0)
    return replace(
        StudyConfig(),
        profile="smoke",
        device=device,
        workers=workers,
        fraction=0.02,
        seeds=(0,),
        full=one,
        tiles=one,
        teacher=one,
        pruned=one,
        qat=replace(one, lr0=1e-4, warmup_epochs=0.0),
        val_images=20,
        test_images=20,
        sahi_images=5,
        calibration_tiles=16,
        bootstrap=20,
        warmup=2,
    )


def full(device: str, workers: int) -> StudyConfig:
    return replace(StudyConfig(), device=device, workers=workers)


PROFILES = {"full": full, "smoke": smoke}
