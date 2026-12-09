"""The NumPy camera model equals OpenCV's, and the camera contract holds OpenCV's form."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from edgeml.geometry import lens
from edgeml.geometry.contracts import Camera, GeometryError


@settings(max_examples=80, deadline=None)
@given(
    rvec=st.lists(st.floats(-3, 3), min_size=3, max_size=3),
    tvec=st.tuples(st.floats(-100, 100), st.floats(-100, 100), st.floats(200, 900)),
    focal=st.tuples(st.floats(200, 3000), st.floats(200, 3000)),
    principal=st.tuples(st.floats(100, 1000), st.floats(100, 800)),
    distortion=st.tuples(
        st.floats(-0.5, 0.5),
        st.floats(-0.3, 0.3),
        st.floats(-0.01, 0.01),
        st.floats(-0.01, 0.01),
        st.floats(-0.2, 0.2),
    ),
)
def test_projection_equals_opencvs(
    rvec: list[float],
    tvec: tuple[float, float, float],
    focal: tuple[float, float],
    principal: tuple[float, float],
    distortion: tuple[float, ...],
) -> None:
    matrix = np.array([[focal[0], 0, principal[0]], [0, focal[1], principal[1]], [0, 0, 1.0]])
    points = np.random.default_rng(0).uniform(-80, 80, (200, 3)) * [1, 1, 0.05]
    r, t, d = np.array(rvec), np.array(tvec), np.array(distortion)
    expected, _ = cv2.projectPoints(points, r, t, matrix, d)
    assert lens.project(points, r, t, matrix, d) == pytest.approx(expected.reshape(-1, 2), abs=1e-6)
    rotation, _ = cv2.Rodrigues(r)
    assert lens.rotation_matrix(r) == pytest.approx(rotation, abs=1e-12)


def test_a_zero_rotation_vector_is_the_identity() -> None:
    assert lens.rotation_matrix(np.zeros(3)) == pytest.approx(np.eye(3))


def camera_with(matrix: np.ndarray, distortion: np.ndarray | None = None) -> Camera:
    return Camera(matrix, np.zeros(5) if distortion is None else distortion, 640, 480)


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        (np.array([[500.0, 1.0, 320], [0, 500, 240], [0, 0, 1]]), "no skew"),
        (np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 2]]), "no skew"),
        (np.eye(2), "3 x 3"),
        (np.array([[np.nan, 0, 320], [0, 500, 240], [0, 0, 1]]), "finite"),
        (np.array([[-500.0, 0, 320], [0, 500, 240], [0, 0, 1]]), "positive"),
    ],
)
def test_a_camera_matrix_must_have_opencvs_form(matrix: np.ndarray, message: str) -> None:
    with pytest.raises(GeometryError, match=message):
        camera_with(matrix)


def test_a_camera_needs_five_finite_lens_terms() -> None:
    matrix = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
    with pytest.raises(GeometryError, match="5 finite terms"):
        camera_with(matrix, np.zeros(4))


def test_a_camera_survives_its_own_file_format_and_rejects_unknown_fields() -> None:
    matrix = np.array([[500.0, 0, 320], [0, 501, 240], [0, 0, 1]])
    camera = Camera(matrix, np.array([-0.2, 0.05, 0.001, 0.0, 0.0]), 640, 480, 0.12, 15)
    again = Camera.from_dict(camera.to_dict())
    assert again.matrix == pytest.approx(camera.matrix)
    assert again.distortion == pytest.approx(camera.distortion)
    assert (again.width, again.height, again.rms_px, again.views) == (640, 480, 0.12, 15)
    with pytest.raises(GeometryError, match="unknown camera fields"):
        Camera.from_dict({**camera.to_dict(), "focal": 1.0})
