"""The evaluator against pycocotools, and VisDrone's ignored-region rule against the toolkit."""

from __future__ import annotations

import numpy as np
import pytest
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from edgeml.vision import evaluate as ev
from edgeml.vision.boxes import ignored_region_sums, mostly_ignored
from edgeml.vision.contracts import CLASSES, Detections, Truth, VisionError

NO_REGIONS = np.zeros((0, 4))


def random_boxes(rng: np.random.Generator, count: int, width: int, height: int) -> np.ndarray:
    # Sizes from 4 to 160 px so every area range of pycocotools is populated.
    side = rng.uniform(4, 160, size=(count, 2))
    corner = rng.uniform(0, 1, size=(count, 2)) * (np.array([width, height]) - side)
    return np.column_stack([corner, corner + side])


def random_scene(rng: np.random.Generator, images: int) -> tuple[list[Truth], list[Detections]]:
    truths, found = [], []
    for i in range(images):
        width, height = 640, 480
        n = int(rng.integers(0, 25))
        boxes = random_boxes(rng, n, width, height)
        classes = rng.integers(0, 4, size=n)
        truths.append(Truth(f"im{i}", width, height, boxes, classes, NO_REGIONS))
        # Detections: jittered copies of some truth boxes plus false alarms, with score ties.
        keep = rng.random(n) < 0.8
        jitter = rng.normal(0, 6, size=(int(keep.sum()), 4))
        hits = boxes[keep] + jitter
        hits = np.column_stack([hits[:, :2], np.maximum(hits[:, 2:], hits[:, :2] + 1)])
        false = random_boxes(rng, int(rng.integers(0, 10)), width, height)
        det_boxes = np.vstack([hits, false])
        det_classes = np.concatenate([classes[keep], rng.integers(0, 4, size=false.shape[0])])
        scores = np.round(rng.uniform(0.01, 1.0, size=det_boxes.shape[0]), 2)
        found.append(Detections.of(det_boxes, scores, det_classes))
    return truths, found


def pycocotools_tables(truths: list[Truth], found: list[Detections]) -> COCOeval:
    images: list[dict[str, object]] = []
    annotations: list[dict[str, object]] = []
    results: list[dict[str, object]] = []
    for i, (truth, det) in enumerate(zip(truths, found, strict=True), start=1):
        images.append({"id": i, "width": truth.width, "height": truth.height})
        for box, cls in zip(truth.boxes, truth.classes, strict=True):
            w, h = box[2] - box[0], box[3] - box[1]
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": i,
                    "category_id": int(cls) + 1,
                    "bbox": [box[0], box[1], w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
        for box, score, cls in zip(det.boxes, det.scores, det.classes, strict=True):
            results.append(
                {
                    "image_id": i,
                    "category_id": int(cls) + 1,
                    "bbox": [box[0], box[1], box[2] - box[0], box[3] - box[1]],
                    "score": float(score),
                }
            )
    gt = COCO()
    gt.dataset = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": c + 1, "name": n} for c, n in enumerate(CLASSES)],
    }
    gt.createIndex()
    coco_eval = COCOeval(gt, gt.loadRes(results), "bbox")
    coco_eval.params.maxDets = [ev.MAX_DETECTIONS]
    coco_eval.evaluate()
    coco_eval.accumulate()
    return coco_eval


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_precision_and_recall_equal_pycocotools(
    seed: int, capsys: pytest.CaptureFixture[str]
) -> None:
    truths, found = random_scene(np.random.default_rng(seed), images=12)
    reference = pycocotools_tables(truths, found)
    capsys.readouterr()  # pycocotools prints progress
    mine = ev.evaluate(truths, found)
    for a, name in enumerate(ev.AREA_RANGES):
        precision, recall = mine._table(name, np.ones(len(truths)))
        theirs_p = reference.eval["precision"][:, :, :, a, 0].transpose(0, 2, 1)  # (T, K, R)
        theirs_r = reference.eval["recall"][:, :, a, 0]
        np.testing.assert_allclose(precision, theirs_p, atol=1e-12)
        np.testing.assert_allclose(recall, theirs_r, atol=1e-12)


def test_summary_is_the_mean_over_valid_classes_and_thresholds() -> None:
    truths, found = random_scene(np.random.default_rng(5), images=8)
    mine = ev.evaluate(truths, found)
    precision, _ = mine._table("all", np.ones(len(truths)))
    assert mine.metrics()["ap"] == pytest.approx(100 * precision[precision > -1].mean())
    # Classes 4..9 never occur, so they are excluded rather than counted as zero.
    assert np.isnan(mine.metrics()["ap_truck"])


def test_perfect_detections_score_100() -> None:
    truths, _ = random_scene(np.random.default_rng(3), images=5)
    perfect = [Detections.of(t.boxes, np.ones(len(t.classes)), t.classes) for t in truths]
    metrics = ev.evaluate(truths, perfect).metrics()
    assert metrics["ap"] == pytest.approx(100.0)
    assert metrics["ar500"] == pytest.approx(100.0)


def test_unit_weights_reproduce_the_point_estimate_and_intervals_contain_it() -> None:
    truths, found = random_scene(np.random.default_rng(4), images=10)
    result = ev.evaluate(truths, found)
    point = result.metrics()
    np.testing.assert_equal(result.metrics(np.ones(10)), point)  # NaN-aware
    low, high = result.bootstrap(np.random.default_rng(0), replicates=50)["ap"]
    assert low <= point["ap"] <= high


def test_a_paired_difference_of_an_evaluation_with_itself_is_zero() -> None:
    truths, found = random_scene(np.random.default_rng(6), images=10)
    result = ev.evaluate(truths, found)
    point, (low, high) = ev.paired_difference(result, result, rng_seed=1, replicates=20)
    assert point == 0.0
    assert low == high == 0.0


def test_mismatched_inputs_are_refused() -> None:
    truths, found = random_scene(np.random.default_rng(7), images=3)
    with pytest.raises(VisionError, match="3 images of truth but 2"):
        ev.evaluate(truths, found[:2])


def toolkit_drop(boxes: np.ndarray, regions: np.ndarray, width: int, height: int) -> np.ndarray:
    """dropObjectsInIgr.m line by line, 1-based like MATLAB, for xyxy input."""
    image = np.zeros((height + 1, width + 1))
    for x1, y1, x2, y2 in regions:
        x, y, w, h = (max(1, int(v)) for v in (x1, y1, x2 - x1, y2 - y1))
        image[y : min(height, y + h) + 1, x : min(width, x + w) + 1] = 1
    image[0, :] = 0
    image[:, 0] = 0
    integral = image.cumsum(0).cumsum(1)
    dropped = []
    for x1, y1, x2, y2 in boxes:
        x, y, w, h = (max(1, int(np.floor(v + 0.5))) for v in (x1, y1, x2 - x1, y2 - y1))
        x, y = max(1, min(width, x)), max(1, min(height, y))
        tl, tr = integral[y, x], integral[y, min(width, x + w)]
        bottom = max(1, min(height, y + h))
        bl, br = integral[bottom, x], integral[bottom, min(width, x + w)]
        dropped.append((tl + br - tr - bl) / (h * w) >= 0.5)
    return np.array(dropped, dtype=bool)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_ignored_region_rule_equals_the_toolkit(seed: int) -> None:
    rng = np.random.default_rng(seed)
    width, height = 300, 200
    regions = np.round(random_boxes(rng, 4, width, height))
    boxes = random_boxes(rng, 200, width, height) * rng.uniform(0.3, 1.0)
    mine = mostly_ignored(boxes, ignored_region_sums(regions, width, height))
    np.testing.assert_array_equal(mine, toolkit_drop(boxes, regions, width, height))


def test_truth_and_detections_inside_ignored_regions_are_not_scored() -> None:
    region = np.array([[0.0, 0.0, 100.0, 100.0]])
    truth = Truth(
        "a",
        200,
        200,
        np.array([[10.0, 10, 40, 40], [120, 120, 160, 160]]),
        np.array([0, 0]),
        region,
    )
    inside_only = Detections.of([[12.0, 12, 38, 38]], [0.9], [0])
    # The only detection lies in the ignored region; the remaining truth box is missed, so AP 0,
    # not "a false positive and a miss".
    result = ev.evaluate([truth], [inside_only])
    assert result.scored[(0, "all")].scores.size == 0
    assert result.metrics()["ap"] == 0.0


def test_an_image_scores_its_500_best_detections_across_classes() -> None:
    # The toolkit's calcAccuracy.m keeps an image's first 500 detections before it splits them by
    # class, so a class whose detections all rank below 500 others is not scored at all.
    truth = Truth(
        "a",
        1000,
        1000,
        np.array([[10.0, 10, 50, 50], [500, 500, 540, 540]]),
        np.array([0, 1]),
        NO_REGIONS,
    )
    corners = np.column_stack([np.arange(500) % 20 * 20.0 + 600, np.arange(500) // 20 * 20.0])
    misses = np.column_stack([corners, corners + 10])
    boxes = np.vstack([misses, [[500.0, 500, 540, 540]]])
    scores = np.concatenate([np.full(500, 0.9), [0.5]])
    classes = np.concatenate([np.zeros(500, dtype=np.int64), [1]])
    result = ev.evaluate([truth], [Detections.of(boxes, scores, classes)])
    assert result.scored[(1, "all")].scores.size == 0
    assert result.metrics()["ap_people"] == 0.0


def test_detections_in_ignored_regions_do_not_count_toward_the_500() -> None:
    # The toolkit drops them first (dropObjectsInIgr.m), then takes the first 500.
    truth = Truth(
        "a",
        1000,
        1000,
        np.array([[500.0, 500, 540, 540]]),
        np.array([0]),
        np.array([[0.0, 0, 300, 300]]),
    )
    corners = np.column_stack([np.arange(500) % 25 * 10.0, np.arange(500) // 25 * 10.0])
    inside = np.column_stack([corners, corners + 8])
    boxes = np.vstack([inside, [[500.0, 500, 540, 540]]])
    scores = np.concatenate([np.full(500, 0.9), [0.5]])
    result = ev.evaluate([truth], [Detections.of(boxes, scores, np.zeros(501, dtype=np.int64))])
    assert result.metrics()["ap"] == pytest.approx(100.0)
