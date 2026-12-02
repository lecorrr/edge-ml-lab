"""Fitting autoencoders, and distillation from a teacher's reconstructions.

Distillation here needs no custom loop. For mean squared error,
(1 - a) * |s - x|^2 + a * |s - t|^2 = |s - ((1 - a) x + a t)|^2 + constant,
so training the student on the blended target (1 - a) x + a t is exactly the weighted sum of
"reconstruct the input" and "reconstruct what the teacher reconstructs".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from edgeml.sensors.contracts import FloatArray, SensorsError
from edgeml.sensors.tfenv import keras


@dataclass(frozen=True)
class FitSettings:
    epochs: int = 60
    batch_size: int = 64
    patience: int = 6
    learning_rate: float = 1e-3

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1 or self.patience < 1:
            raise SensorsError(f"epochs, batch size and patience must be positive: {self}")
        if not 0 < self.learning_rate < 1:
            raise SensorsError(f"learning rate {self.learning_rate} is outside (0, 1)")


@dataclass(frozen=True)
class FitExtras:
    """Distillation targets in place of the inputs, and callbacks such as pruning's."""

    targets: FloatArray | None = None
    callbacks: tuple[Any, ...] = ()


def fit_autoencoder(
    model: Any,
    train: FloatArray,
    validation: FloatArray,
    settings: FitSettings,
    extras: FitExtras | None = None,
) -> dict[str, list[float]]:
    """Fit on the targets (default: the inputs); early stopping judges plain reconstruction."""
    extras = extras or FitExtras()
    targets = extras.targets
    if targets is not None and targets.shape != train.shape:
        raise SensorsError(f"targets {targets.shape} do not match inputs {train.shape}")
    model.compile(optimizer=keras.optimizers.Adam(settings.learning_rate), loss="mse")
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=settings.patience, restore_best_weights=True
    )
    history = model.fit(
        train,
        train if targets is None else targets,
        validation_data=(validation, validation),
        epochs=settings.epochs,
        batch_size=settings.batch_size,
        shuffle=True,
        verbose=0,
        callbacks=[early_stopping, *extras.callbacks],
    )
    return {key: [float(v) for v in values] for key, values in history.history.items()}


def blended_targets(windows: FloatArray, teacher: FloatArray, alpha: float) -> FloatArray:
    if not 0.0 <= alpha <= 1.0:
        raise SensorsError(f"distillation weight must be in 0..1, got {alpha}")
    if teacher.shape != windows.shape:
        raise SensorsError(f"teacher output {teacher.shape} does not match {windows.shape}")
    return ((1.0 - alpha) * windows + alpha * teacher).astype(np.float32)


def fit_like_skab(model: Any, windows: FloatArray) -> None:
    """SKAB's Conv_AE.fit: 100 epochs, batch 32, last 10% held out, patience 5, last weights."""
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="mse")
    model.fit(
        windows,
        windows,
        epochs=100,
        batch_size=32,
        validation_split=0.1,
        verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, mode="min")],
    )
