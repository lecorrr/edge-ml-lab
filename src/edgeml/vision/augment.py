"""The Albumentations pipeline for drone footage.

Pixel-level transforms only: Ultralytics already applies mosaic, scale, translation, flips and
HSV jitter to image and boxes together, and a pixel transform cannot move a box. Each transform
stands for something a drone camera does to its frames.
"""

from __future__ import annotations

import albumentations as A


def aerial_transforms() -> list[A.BasicTransform]:
    return [
        # Platform motion and vibration during the exposure.
        A.MotionBlur(blur_limit=(3, 7), p=0.15),
        # Sensor noise in poor light, grey and colour.
        A.GaussNoise(std_range=(0.02, 0.06), p=0.1),
        A.ISONoise(color_shift=(0.01, 0.04), intensity=(0.1, 0.4), p=0.1),
        # Frames that went through a video encoder on the link.
        A.ImageCompression(quality_range=(40, 90), p=0.25),
        # Exposure and time of day.
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.2),
        A.RandomGamma(gamma_limit=(80, 120), p=0.1),
        # Detail lost to digital zoom or a downscaled stream.
        A.Downscale(scale_range=(0.5, 0.9), p=0.1),
    ]
