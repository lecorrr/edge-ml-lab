"""The sensors study: SKAB's baseline, teachers, students and int8 variants.

The data roles (train, selection, test) are described in ARCHITECTURE.md.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from edgeml.sensors import compress, models, selection, synthetic
from edgeml.sensors.contracts import (
    CALIBRATION_ROWS,
    WINDOW,
    Experiment,
    FloatArray,
    Reconstructor,
    ResultRow,
    Stage,
)
from edgeml.sensors.evaluate import Evaluation, evaluate
from edgeml.sensors.preprocess import Standardizer, windows
from edgeml.sensors.runtimes import (
    KerasReconstructor,
    TFLMReconstructor,
    int8_parity,
    minimal_arena_bytes,
)
from edgeml.sensors.skab import Dataset
from edgeml.sensors.tfenv import keras, seed_everything
from edgeml.sensors.train import (
    FitExtras,
    FitSettings,
    blended_targets,
    fit_autoencoder,
    fit_like_skab,
)

NORMAL_TRAIN_SHARE = 0.7
CHUNK_ROWS = 1000
EPISODES = 25
EPISODE_SEED = 1234
PROBE_WINDOWS = 200

BUILDERS: dict[str, Callable[[int, int], Any]] = {
    "student": models.student_conv_ae,
    "gru_teacher": models.gru_ae,
    "transformer_teacher": models.transformer_ae,
}
TEACHERS = ("gru_teacher", "transformer_teacher")


@dataclass(frozen=True)
class StudyConfig:
    seeds: tuple[int, ...] = (0, 1, 2)
    reproduce_baseline: bool = True
    student: FitSettings = field(
        default_factory=lambda: FitSettings(epochs=60, batch_size=64, patience=6)
    )
    teacher: FitSettings = field(
        default_factory=lambda: FitSettings(epochs=60, batch_size=128, patience=6)
    )
    finetune: FitSettings = field(
        default_factory=lambda: FitSettings(
            epochs=15, batch_size=64, patience=4, learning_rate=5e-4
        )
    )
    distill_alpha: float = 0.5
    magnitude_sparsity: float = 0.5
    structured_keep: tuple[int, int] = (8, 4)
    # An int8 variant may ship if its synthetic F1 is at most this far below the float student.
    deploy_tolerance: float = 0.02


def capped(config: StudyConfig, epochs: int) -> StudyConfig:
    """The same study with every fit capped at `epochs` and no baseline: a smoke run."""

    def cap(settings: FitSettings) -> FitSettings:
        return replace(settings, epochs=min(settings.epochs, epochs))

    return replace(
        config,
        reproduce_baseline=False,
        student=cap(config.student),
        teacher=cap(config.teacher),
        finetune=cap(config.finetune),
    )


@dataclass(frozen=True)
class StudyData:
    experiments: list[Experiment]
    train: FloatArray
    validation: FloatArray
    episodes: list[Experiment]

    @property
    def channels(self) -> int:
        return int(self.train.shape[-1])


def prepare(dataset: Dataset) -> StudyData:
    split = int(NORMAL_TRAIN_SHARE * dataset.normal.shape[0])
    normal_train, normal_validation = dataset.normal[:split], dataset.normal[split:]
    calibration = [
        windows(Standardizer.fit(e.calibration).apply(e.calibration)) for e in dataset.experiments
    ]
    return StudyData(
        experiments=dataset.experiments,
        train=np.concatenate([*calibration, *_chunk_windows(normal_train)]),
        validation=np.concatenate(list(_chunk_windows(normal_validation))),
        episodes=synthetic.episodes(
            normal_validation, np.random.default_rng(EPISODE_SEED), count=EPISODES
        ),
    )


def _chunk_windows(rows: FloatArray) -> Iterator[FloatArray]:
    """Windows of each chunk, standardised on the chunk's own first rows as a device would."""
    for start in range(0, rows.shape[0], CHUNK_ROWS):
        chunk = rows[start : start + CHUNK_ROWS]
        if chunk.shape[0] < CALIBRATION_ROWS + WINDOW:
            continue
        yield windows(Standardizer.fit(chunk[:CALIBRATION_ROWS]).apply(chunk))


def skab_baseline(experiments: list[Experiment], seed: int) -> Evaluation:
    """SKAB's protocol unchanged: a Conv-AE trained per experiment on its first 400 rows."""
    seed_everything(seed)

    def trained_for(experiment: Experiment) -> KerasReconstructor:
        standardizer = Standardizer.fit(experiment.calibration)
        own = windows(standardizer.apply(experiment.calibration))
        model = models.skab_conv_ae(WINDOW, own.shape[-1])
        fit_like_skab(model, own)
        return KerasReconstructor(model, broadcast_single_channel=True)

    return evaluate(experiments, trained_for, np.random.default_rng(seed))


@dataclass(frozen=True)
class Trained:
    model: Any
    selection: Evaluation  # on synthetic episodes

    @property
    def selection_f1(self) -> float:
        return self.selection.pooled.f1


@dataclass(frozen=True)
class Distillation:
    teacher: Any
    alpha: float


def train_global(
    data: StudyData,
    builder: str,
    seed: int,
    settings: FitSettings,
    distillation: Distillation | None = None,
) -> Trained:
    """One model for all experiments, optionally distilled from a teacher."""
    seed_everything(seed)
    model = BUILDERS[builder](WINDOW, data.channels)
    targets = None
    if distillation is not None:
        teacher_out = KerasReconstructor(distillation.teacher).reconstruct(data.train)
        targets = blended_targets(data.train, teacher_out, distillation.alpha)
    fit_autoencoder(model, data.train, data.validation, settings, FitExtras(targets))
    episodes = evaluate(
        data.episodes, _always(KerasReconstructor(model)), np.random.default_rng(seed)
    )
    return Trained(model, episodes)


def score_on_skab(data: StudyData, reconstructor: Reconstructor, seed: int) -> Evaluation:
    return evaluate(data.experiments, _always(reconstructor), np.random.default_rng(seed))


def _always(reconstructor: Reconstructor) -> Callable[[Experiment], Reconstructor]:
    return lambda _: reconstructor


@dataclass(frozen=True)
class Candidate:
    row: ResultRow
    model: bytes


@dataclass(frozen=True)
class StudyResult:
    rows: list[ResultRow]
    deployed: ResultRow
    int8_models: dict[str, bytes]

    @property
    def deployed_model(self) -> bytes:
        return self.int8_models[self.deployed.name]


@dataclass
class _Recorder:
    log: Callable[[str], None]
    on_row: Callable[[ResultRow], None]
    rows: list[ResultRow] = field(default_factory=list)

    def add(self, row: ResultRow) -> None:
        self.rows.append(row)
        self.on_row(row)


def run_study(
    data: StudyData,
    config: StudyConfig,
    log: Callable[[str], None],
    on_row: Callable[[ResultRow], None],
) -> StudyResult:
    """Run every stage; `on_row` receives each result as soon as it exists."""
    recorder = _Recorder(log, on_row)
    if config.reproduce_baseline:
        _run_baseline(data, config, recorder)
    teacher_kind, teachers = _train_teachers(data, config, recorder)
    base = _train_students(data, config, teacher_kind, teachers, recorder)
    candidates = []
    for name, variant in _compressed_variants(base.model, data, config).items():
        candidate = _measure(name, variant, data)
        extra = candidate.row.extra
        log(
            f"{name}: synthetic F1 {candidate.row.selection_f1}, "
            f"{extra['flash_bytes']} B, arena {extra['arena_bytes']} B"
        )
        recorder.add(candidate.row)
        candidates.append(candidate)
    deployed = selection.deployment_choice(
        [c.row for c in candidates], base.selection_f1, config.deploy_tolerance
    )
    log(f"deployed: {deployed.name}")
    return StudyResult(recorder.rows, deployed, {c.row.name: c.model for c in candidates})


def _run_baseline(data: StudyData, config: StudyConfig, recorder: _Recorder) -> None:
    for seed in config.seeds:
        summary = skab_baseline(data.experiments, seed).summary()
        recorder.add(
            ResultRow("skab_conv_ae (per experiment)", Stage.BASELINE, seed, None, summary)
        )
        recorder.log(f"baseline seed {seed}: F1 {summary['f1']}")


def _train_teachers(
    data: StudyData, config: StudyConfig, recorder: _Recorder
) -> tuple[str, dict[int, Trained]]:
    teachers: dict[str, dict[int, Trained]] = {}
    for kind in TEACHERS:
        teachers[kind] = {}
        for seed in config.seeds:
            trained = train_global(data, kind, seed, config.teacher)
            teachers[kind][seed] = trained
            recorder.add(_row(kind, Stage.TEACHER, seed, trained, data))
            recorder.log(f"{kind} seed {seed}: synthetic F1 {trained.selection_f1:.3f}")
    chosen = selection.best_by_mean(
        {kind: [t.selection_f1 for t in runs.values()] for kind, runs in teachers.items()}
    )
    recorder.log(f"teacher chosen on synthetic episodes: {chosen}")
    return chosen, teachers[chosen]


def _train_students(
    data: StudyData,
    config: StudyConfig,
    teacher_kind: str,
    teachers: dict[int, Trained],
    recorder: _Recorder,
) -> Trained:
    distilled_name = f"student distilled from {teacher_kind}"
    students: dict[str, dict[int, Trained]] = {"plain": {}, "distilled": {}}
    for seed in config.seeds:
        plain = train_global(data, "student", seed, config.student)
        recorder.add(_row("student", Stage.STUDENT, seed, plain, data))
        distillation = Distillation(teachers[seed].model, config.distill_alpha)
        distilled = train_global(data, "student", seed, config.student, distillation)
        recorder.add(_row(distilled_name, Stage.STUDENT, seed, distilled, data))
        students["plain"][seed], students["distilled"][seed] = plain, distilled
        recorder.log(
            f"students seed {seed}: plain {plain.selection_f1:.3f}, "
            f"distilled {distilled.selection_f1:.3f}"
        )
    variant = selection.best_by_mean(
        {name: [s.selection_f1 for s in runs.values()] for name, runs in students.items()}
    )
    best_seed = max(config.seeds, key=lambda s: students[variant][s].selection_f1)
    recorder.log(f"student chosen on synthetic episodes: {variant}, seed {best_seed}")
    return students[variant][best_seed]


def _row(name: str, stage: Stage, seed: int, trained: Trained, data: StudyData) -> ResultRow:
    test = score_on_skab(data, KerasReconstructor(trained.model), seed).summary()
    extra = {"parameters": int(trained.model.count_params())}
    return ResultRow(name, stage, seed, round(trained.selection_f1, 4), test, extra)


@dataclass(frozen=True)
class _Variant:
    model: Any
    architecture: Any  # for counting MACs: QAT wraps its layers, so it counts the base model


def _compressed_variants(base: Any, data: StudyData, config: StudyConfig) -> dict[str, _Variant]:
    # The fine-tunes share TensorFlow's random state: their order is part of the result.
    qat = compress.quantization_aware(_clone(base), data.train, data.validation, config.finetune)
    pruned = compress.magnitude_pruned(
        _clone(base), config.magnitude_sparsity, data.train, data.validation, config.finetune
    )
    narrower = compress.channel_pruned(base, config.structured_keep)
    fit_autoencoder(narrower, data.train, data.validation, config.finetune)
    wide, narrow = config.structured_keep
    return {
        "int8 PTQ": _Variant(base, base),
        "int8 QAT": _Variant(qat, base),
        f"pruned {config.magnitude_sparsity:.0%} + int8 PTQ": _Variant(pruned, pruned),
        f"channels {wide}/{narrow} + int8 PTQ": _Variant(narrower, narrower),
    }


def _clone(model: Any) -> Any:
    copy = keras.models.clone_model(model)
    copy.set_weights(model.get_weights())
    return copy


def _measure(name: str, variant: _Variant, data: StudyData) -> Candidate:
    """Convert to int8 and measure it through TFLite Micro."""
    tflite = compress.to_int8_tflite(variant.model, data.train)
    arena = minimal_arena_bytes(tflite)
    tflm = TFLMReconstructor(tflite, label=name, arena_bytes=arena)
    episodes = evaluate(data.episodes, _always(tflm), np.random.default_rng(0))
    probe = data.train[:: max(1, len(data.train) // PROBE_WINDOWS)]
    extra: dict[str, object] = {
        "flash_bytes": len(tflite),
        "gzip_bytes": compress.gzip_bytes(tflite),
        "arena_bytes": arena,
        "macs": compress.multiply_accumulates(variant.architecture),
        "tflm_vs_litert_reference_differing_windows": int8_parity(tflite, probe, arena),
        "tflm_vs_litert_xnnpack_differing_windows": int8_parity(
            tflite, probe, arena, reference_kernels=False
        ),
        "probe_windows": len(probe),
    }
    test = score_on_skab(data, tflm, 0).summary()
    row = ResultRow(name, Stage.INT8, None, round(episodes.pooled.f1, 4), test, extra)
    return Candidate(row, tflite)
