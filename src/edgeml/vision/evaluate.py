"""COCO-style detection metrics with VisDrone's ignored regions. NumPy only.

Matching and accumulation follow pycocotools' COCOeval line for line (greedy matching by score,
ignored ground truth sorted last, 101 recall points, a precision envelope), so the numbers equal
pycocotools' on the same input; a test holds the two together. Two VisDrone choices on top:

- ground truth and detections with at least half their area in an ignored region are dropped
  first, as the official toolkit's `dropObjectsInIgr.m` does;
- then an image's 500 highest-scoring detections are scored, all classes together: the toolkit's
  `calcAccuracy.m` takes the first 500 lines of an image's results before splitting them by
  class. pycocotools would keep 500 per class, which only matters past 500 boxes per image.

The official MATLAB toolkit computes VOC-style AP and weights classes by the number of images
that contain them, so its numbers differ from these and from most published COCO-style figures.

Matching depends only on one image, so it is done once; a bootstrap over images then reweights
the matched detections instead of matching again.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from edgeml.vision.boxes import areas, ignored_region_sums, iou, mostly_ignored
from edgeml.vision.contracts import CLASSES, Detections, FloatArray, IntArray, Truth, VisionError

BoolArray = npt.NDArray[np.bool_]

IOU_THRESHOLDS: FloatArray = np.linspace(0.5, 0.95, 10)
RECALL_POINTS: FloatArray = np.linspace(0.0, 1.0, 101)
MAX_DETECTIONS = 500
# pycocotools' ranges, bounds inclusive on both sides as there.
AREA_RANGES: dict[str, tuple[float, float]] = {
    "all": (0.0, 1e5**2),
    "small": (0.0, 32.0**2),
    "medium": (32.0**2, 96.0**2),
    "large": (96.0**2, 1e5**2),
}


@dataclass(frozen=True)
class _Scored:
    """Every scored detection of one class in one area range, across images."""

    scores: FloatArray  # (n,)
    image: IntArray  # (n,)
    true_positive: BoolArray  # (T, n)
    false_positive: BoolArray  # (T, n)
    truth_counts: IntArray  # (images,) ground truth that counts, per image


@dataclass(frozen=True)
class Evaluation:
    """Matched detections of every image; `metrics` turns them into AP and recall."""

    images: int
    scored: dict[tuple[int, str], _Scored]

    def metrics(
        self, weights: FloatArray | None = None, area_names: Sequence[str] = tuple(AREA_RANGES)
    ) -> dict[str, float]:
        """AP and recall in percent.

        `weights` (one per image) reweights images for a bootstrap; `area_names` limits the work
        to the ranges whose metrics are needed ("all" gives AP, AP50, AP75, AR and per class).
        """
        w = np.ones(self.images) if weights is None else weights
        result: dict[str, float] = {}
        for name in area_names:
            precision, recall = self._table(name, w)
            if name != "all":
                result[f"ap_{name}"] = _mean_valid(precision)
                continue
            result["ap"] = _mean_valid(precision)
            result["ap50"] = _mean_valid(precision[0])
            result["ap75"] = _mean_valid(precision[5])
            result["ar500"] = _mean_valid(recall)
            for index, cls in enumerate(CLASSES):
                result[f"ap_{cls}"] = _mean_valid(precision[:, index])
        return result

    def bootstrap(
        self, rng: np.random.Generator, replicates: int, keys: Sequence[str] = ("ap", "ap_small")
    ) -> dict[str, tuple[float, float]]:
        """95% percentile intervals of `keys`, resampling images with replacement."""
        return {k: _interval(v) for k, v in self.resample(rng, replicates, keys).items()}

    def resample(
        self, rng: np.random.Generator, replicates: int, keys: Sequence[str]
    ) -> dict[str, list[float]]:
        """The bootstrap distribution of `keys`. Give two evaluations of the same images the
        same seed and the resamples pair up, so their difference has an interval too."""
        needed = sorted({_area_of(key) for key in keys})
        samples: dict[str, list[float]] = {key: [] for key in keys}
        for _ in range(replicates):
            values = self.metrics(resample_weights(rng, self.images), needed)
            for key in keys:
                samples[key].append(values[key])
        return samples

    def _table(self, area: str, weights: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Precision (T, K, R) and recall (T, K); -1 where a class has no counted truth."""
        t, k = len(IOU_THRESHOLDS), len(CLASSES)
        precision = -np.ones((t, k, len(RECALL_POINTS)))
        recall = -np.ones((t, k))
        for c in range(k):
            scored = self.scored.get((c, area))
            if scored is None:
                continue
            counted = float(np.dot(weights, scored.truth_counts))
            if counted == 0:
                continue
            precision[:, c], recall[:, c] = _curves(scored, weights, counted)
        return precision, recall


def _area_of(key: str) -> str:
    for name in ("small", "medium", "large"):
        if key == f"ap_{name}":
            return name
    return "all"


def paired_difference(
    a: Evaluation, b: Evaluation, rng_seed: int, replicates: int, key: str = "ap"
) -> tuple[float, tuple[float, float]]:
    """`key` of b minus a, and its 95% interval from resampling the same images for both."""
    if a.images != b.images:
        raise VisionError(f"paired bootstrap needs the same images: {a.images} vs {b.images}")
    first = a.resample(np.random.default_rng(rng_seed), replicates, (key,))[key]
    second = b.resample(np.random.default_rng(rng_seed), replicates, (key,))[key]
    point = (
        b.metrics(area_names=(_area_of(key),))[key] - a.metrics(area_names=(_area_of(key),))[key]
    )
    return point, _interval([y - x for x, y in zip(first, second, strict=True)])


def resample_weights(rng: np.random.Generator, images: int) -> FloatArray:
    """How often each image appears in one bootstrap resample."""
    draws = rng.integers(0, images, size=images)
    return np.bincount(draws, minlength=images).astype(np.float64)


def _interval(values: list[float]) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def _mean_valid(values: FloatArray) -> float:
    valid = values[values > -1]
    return float(100 * valid.mean()) if valid.size else float("nan")


def _curves(scored: _Scored, weights: FloatArray, counted: float) -> tuple[FloatArray, FloatArray]:
    w = weights[scored.image]
    tp = np.cumsum(scored.true_positive * w, axis=1)
    fp = np.cumsum(scored.false_positive * w, axis=1)
    n = tp.shape[1]
    if n == 0:
        return np.zeros((len(IOU_THRESHOLDS), len(RECALL_POINTS))), np.zeros(len(IOU_THRESHOLDS))
    rc = tp / counted
    pr = tp / (fp + tp + np.spacing(1))
    envelope = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
    sampled = np.zeros((len(IOU_THRESHOLDS), len(RECALL_POINTS)))
    for t in range(len(IOU_THRESHOLDS)):
        at = np.searchsorted(rc[t], RECALL_POINTS, side="left")
        inside = at < n
        sampled[t, inside] = envelope[t, at[inside]]
    return sampled, rc[:, -1]


def evaluate(truths: Sequence[Truth], detections: Sequence[Detections]) -> Evaluation:
    """Match every image's detections to its truth; images in the given order."""
    if len(truths) != len(detections):
        raise VisionError(f"{len(truths)} images of truth but {len(detections)} of detections")
    parts: dict[tuple[int, str], list[tuple[int, _ImageScored]]] = {}
    for index, (truth, found) in enumerate(zip(truths, detections, strict=True)):
        for key, part in _image_parts(truth, found).items():
            parts.setdefault(key, []).append((index, part))
    scored = {key: _concatenate(items, len(truths)) for key, items in parts.items()}
    return Evaluation(len(truths), scored)


@dataclass(frozen=True)
class _ImageScored:
    scores: FloatArray
    true_positive: BoolArray
    false_positive: BoolArray
    truth_count: int


def _image_parts(truth: Truth, found: Detections) -> dict[tuple[int, str], _ImageScored]:
    gt_boxes, gt_classes = truth.boxes, truth.classes
    if truth.ignore.shape[0]:
        sums = ignored_region_sums(truth.ignore, truth.width, truth.height)
        keep_gt = ~mostly_ignored(gt_boxes, sums)
        gt_boxes, gt_classes = gt_boxes[keep_gt], gt_classes[keep_gt]
        found = found.select(~mostly_ignored(found.boxes, sums))
    found = found.select(np.argsort(-found.scores, kind="mergesort")[:MAX_DETECTIONS])
    result = {}
    for c in range(len(CLASSES)):
        g = gt_boxes[gt_classes == c]
        mine = found.select(found.classes == c)
        if g.shape[0] == 0 and len(mine) == 0:
            continue
        order = np.argsort(-mine.scores, kind="mergesort")
        d, s = mine.boxes[order], mine.scores[order]
        overlaps, g_area, d_area = iou(d, g), areas(g), areas(d)
        for name, (low, high) in AREA_RANGES.items():
            g_ignored = (g_area < low) | (g_area > high)
            d_outside = (d_area < low) | (d_area > high)
            result[(c, name)] = _match_image(overlaps, g_ignored, d_outside, s)
    return result


def _match_image(
    overlaps: FloatArray, g_ignored: BoolArray, d_outside: BoolArray, scores: FloatArray
) -> _ImageScored:
    """pycocotools' evaluateImg for one image, class and area range, all IoU thresholds at once."""
    gorder = np.argsort(g_ignored, kind="mergesort")  # ignored truth last
    ious, g_ign = overlaps[:, gorder], g_ignored[gorder]
    t, d, g = len(IOU_THRESHOLDS), ious.shape[0], ious.shape[1]
    matched_to = -np.ones((t, d), dtype=np.int64)
    taken = np.zeros((t, g), dtype=np.bool_)
    floor = np.minimum(IOU_THRESHOLDS, 1 - 1e-10)[:, None]
    for i in range(d if g else 0):
        eligible = ~taken & (ious[i][None, :] >= floor)
        pick = _last_best(eligible & ~g_ign, ious[i])
        pick = np.where(pick >= 0, pick, _last_best(eligible & g_ign, ious[i]))
        hit = pick >= 0
        matched_to[hit, i] = pick[hit]
        taken[np.nonzero(hit)[0], pick[hit]] = True
    matched = matched_to >= 0
    ignored = np.zeros((t, d), dtype=np.bool_)
    ignored[matched] = g_ign[matched_to[matched]]
    ignored |= ~matched & d_outside[None, :]
    return _ImageScored(scores, matched & ~ignored, ~matched & ~ignored, int((~g_ign).sum()))


def _last_best(eligible: BoolArray, row: FloatArray) -> IntArray:
    """Per threshold, the last column holding the largest eligible IoU, or -1 if none.

    pycocotools keeps a candidate whenever its IoU is not below the best so far, so among equal
    IoUs the last one in ground-truth order wins.
    """
    values = np.where(eligible, row[None, :], -1.0)
    last = values.shape[1] - 1 - np.argmax(values[:, ::-1], axis=1)
    result: IntArray = np.where(eligible.any(axis=1), last, -1)
    return result


def _concatenate(items: list[tuple[int, _ImageScored]], images: int) -> _Scored:
    """All images' detections of one class and area, sorted by score as pycocotools does."""
    scores = np.concatenate([part.scores for _, part in items])
    image = np.concatenate([np.full(part.scores.shape[0], i, dtype=np.int64) for i, part in items])
    order = np.argsort(-scores, kind="mergesort")
    tp = np.concatenate([part.true_positive for _, part in items], axis=1)[:, order]
    fp = np.concatenate([part.false_positive for _, part in items], axis=1)[:, order]
    counts = np.zeros(images, dtype=np.int64)
    for i, part in items:
        counts[i] = part.truth_count
    return _Scored(scores[order], image[order], tp, fp, counts)
