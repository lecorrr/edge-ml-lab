"""The pinhole camera with OpenCV's five-term lens distortion, in NumPy.

It equals cv2.projectPoints (a test holds the two to 1e-6 px over random cameras and poses) and
is about three times faster on the two million points of an orthophoto.
"""

from __future__ import annotations

import numpy as np

from edgeml.geometry.contracts import FloatArray


def rotation_matrix(rvec: FloatArray) -> FloatArray:
    """Rodrigues: a rotation vector (axis times angle in radians) to a 3 x 3 matrix."""
    angle = float(np.linalg.norm(rvec))
    if angle < 1e-15:
        return np.eye(3)
    k = rvec / angle
    cross = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    rotation: FloatArray = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross
    return rotation


def project(
    points: FloatArray,
    rvec: FloatArray,
    tvec: FloatArray,
    matrix: FloatArray,
    distortion: FloatArray,
) -> FloatArray:
    """Points (N, 3) in the object's frame to pixels (N, 2): x_cam = R p + t, then the lens."""
    camera = points @ rotation_matrix(rvec).T + tvec
    x, y = camera[:, 0] / camera[:, 2], camera[:, 1] / camera[:, 2]
    k1, k2, p1, p2, k3 = distortion
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    u = matrix[0, 0] * xd + matrix[0, 2]  # no skew term: OpenCV's model has none
    v = matrix[1, 1] * yd + matrix[1, 2]
    pixels: FloatArray = np.column_stack([u, v])
    return pixels
