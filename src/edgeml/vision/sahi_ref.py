"""SAHI's own sliced inference: the reference the batched tiler in runtimes.py is held to."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

from edgeml.vision.config import DetectorSettings
from edgeml.vision.contracts import Detections
from edgeml.vision.runtimes import Image


class SahiDetector:
    """A checkpoint run through SAHI: its slicing, its per-batch inference and its merge."""

    def __init__(self, weights: Path, device: str, settings: DetectorSettings) -> None:
        self.settings = settings
        # SAHI's device selection writes CUDA_VISIBLE_DEVICES ("-1" for the CPU), which would hide
        # the GPU from anything this process starts afterwards; put it back.
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            self.model = AutoDetectionModel.from_pretrained(
                model_type="ultralytics",
                model_path=str(weights),
                confidence_threshold=settings.conf,
                device=device,
                image_size=settings.imgsz,
            )
        finally:
            if visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = visible

    def predict(self, image: Image, tile: int, overlap: float, batch: int) -> Detections:
        """Tiles only, merged with class-aware NMS at IoU 0.5, like the tiler's tiled modes."""
        result = get_sliced_prediction(
            np.ascontiguousarray(image[..., ::-1]),  # SAHI takes RGB
            self.model,
            slice_height=tile,
            slice_width=tile,
            overlap_height_ratio=overlap,
            overlap_width_ratio=overlap,
            perform_standard_pred=False,
            postprocess_type="NMS",
            postprocess_match_metric="IOU",
            postprocess_match_threshold=0.5,
            postprocess_class_agnostic=False,
            batch_size=batch,
            verbose=0,
        )
        items = result.object_prediction_list
        if not items:
            return Detections.empty()
        return Detections.of(
            [p.bbox.to_xyxy() for p in items],
            [min(1.0, p.score.value) for p in items],
            [p.category.id for p in items],
        )
