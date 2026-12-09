"""Structured (channel) pruning of a YOLO detector with Torch-Pruning.

Removing whole channels shrinks every layer that reads them, so the model gets cheaper on any
device; zeroing single weights does not (the sensors track measured the same on a
microcontroller). Three changes make YOLO26 traceable by Torch-Pruning's dependency graph:

- each C2f/C3k2 block's first convolution, whose output `chunk()` splits in two, becomes two
  convolutions with the same weights, so each half can lose channels on its own;
- the attention blocks and the detection head keep their widths: their reshapes by head count
  and anchor grid have no channel mapping the graph can follow, and the head's outputs are the
  class and box layout;
- while tracing, the head returns its raw per-level convolutions instead of decoded boxes.
"""

from __future__ import annotations

import contextlib
import types
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch_pruning as tp
from torch import nn

from edgeml.vision.contracts import VisionError
from edgeml.vision.ultra import ultralytics

_blocks = ultralytics.nn.modules.block
_conv = ultralytics.nn.modules.conv


class SplitC2f(nn.Module):
    """A C2f/C3k2 block whose first convolution is two convolutions; same output, same weights."""

    def __init__(self, block: Any) -> None:
        super().__init__()
        source = block.cv1
        half = int(block.c)
        inputs = source.conv.in_channels
        self.cv0 = _conv.Conv(inputs, half, 1, 1)
        self.cv1 = _conv.Conv(inputs, half, 1, 1)
        for target, rows in ((self.cv0, slice(0, half)), (self.cv1, slice(half, 2 * half))):
            target.conv.weight.data.copy_(source.conv.weight.data[rows])
            for name in ("weight", "bias", "running_mean", "running_var"):
                getattr(target.bn, name).data.copy_(getattr(source.bn, name).data[rows])
            target.bn.eps = source.bn.eps
            target.bn.momentum = source.bn.momentum
            target.act = source.act
        self.m = block.m
        self.cv2 = block.cv2
        # Ultralytics routes outputs between layers by these attributes.
        for attribute in ("i", "f", "type", "np"):
            if hasattr(block, attribute):
                setattr(self, attribute, getattr(block, attribute))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = [self.cv0(x), self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        result: torch.Tensor = self.cv2(torch.cat(y, 1))
        return result


@dataclass(frozen=True)
class PruneFacts:
    ratio: float
    macs_before: int  # multiply-accumulates at the traced input size
    macs_after: int
    params_before: int
    params_after: int


def split_blocks(model: Any) -> int:
    """Replace every C2f-type block of a DetectionModel in place; returns how many."""
    count = 0
    for index, layer in enumerate(model.model):
        if isinstance(layer, _blocks.C2f):
            model.model[index] = SplitC2f(layer)
            count += 1
    return count


def prune(model: Any, ratio: float, imgsz: int = 640) -> PruneFacts:
    """Remove `ratio` of the prunable channels, by group L2 magnitude, in place."""
    if not 0 < ratio < 1:
        raise VisionError(f"pruning ratio must be in (0, 1), got {ratio}")
    model = model.float().cpu()
    head = model.model[-1]
    frozen = [head] + [
        m
        for m in model.modules()
        if isinstance(m, (_blocks.C2PSA, _blocks.PSABlock, _blocks.Attention))
    ]
    example = torch.zeros(1, 3, imgsz, imgsz)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    with _raw_head(head):
        macs_before, params_before = tp.utils.count_ops_and_params(model, example)
        pruner = tp.pruner.MetaPruner(
            model,
            example,
            importance=tp.importance.GroupMagnitudeImportance(p=2),
            pruning_ratio=ratio,
            ignored_layers=frozen,
            round_to=8,  # channel counts that suit GPU kernels
        )
        pruner.step()
        macs_after, params_after = tp.utils.count_ops_and_params(model, example)
    return PruneFacts(
        ratio, int(macs_before), int(macs_after), int(params_before), int(params_after)
    )


@contextlib.contextmanager
def _raw_head(head: Any) -> Iterator[None]:
    """The head returns its per-level convolutions, with no reshape for the tracer to follow."""

    def raw(self: Any, x: list[torch.Tensor]) -> list[torch.Tensor]:
        outputs = []
        for level in range(self.nl):
            outputs += [self.cv2[level](x[level]), self.cv3[level](x[level])]
            if getattr(self, "one2one_cv2", None) is not None:
                outputs += [self.one2one_cv2[level](x[level]), self.one2one_cv3[level](x[level])]
        return outputs

    head.forward = types.MethodType(raw, head)
    try:
        yield
    finally:
        del head.forward  # back to the class's forward


def prune_checkpoint(source: Path, target: Path, ratio: float, imgsz: int) -> PruneFacts:
    """Load a trained checkpoint, prune it, and save it in Ultralytics' checkpoint format."""
    state = torch.load(source, map_location="cpu", weights_only=False)
    model = (state.get("ema") or state["model"]).float()
    if split_blocks(model) == 0:
        raise VisionError(f"{source}: no C2f blocks; is this a YOLO detector?")
    facts = prune(model, ratio, imgsz)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model, "train_args": state.get("train_args", {}), "pruned": facts.__dict__},
        target,
    )
    return facts
