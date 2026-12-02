"""The sensors study, stage by stage: data, SKAB's baseline, teachers, students, selection.

Data roles, fixed before any model was trained:
- train: every experiment's first 400 rows (SKAB's own train part) and the first 70% of the
  anomaly-free recording, cut into SKAB-shaped chunks and standardised the way a device would.
- validation: the last 30% of the anomaly-free recording. Normal windows drive early stopping;
  synthetic episodes cut from it decide between models.
- test: every experiment's rows after the first 400, with SKAB's labels, scored once at the end.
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
EPISODE_SEED = 1234  # fixed: every model is chosen on the same synthetic episodes

BUILDERS: dict[str, Callable[[int, int], Any]] = {
    "student": models.student_conv_ae,
    "gru_teacher": models.gru_ae,
    "transformer_teacher": models.transformer_ae,
}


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
    """Each chunk standardised on its own first 400 rows, as a device calibrates on site."""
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


@dataclass
class Trained:
    model: Any
    history: dict[str, list[float]]
    selection: Evaluation  # on the synthetic episodes, never on SKAB's labels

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
    """One model for every experiment, optionally distilled from a teacher."""
    seed_everything(seed)
    model = BUILDERS[builder](WINDOW, data.channels)
    targets = None
    if distillation is not None:
        teacher_out = KerasReconstructor(distillation.teacher).reconstruct(data.train)
        targets = blended_targets(data.train, teacher_out, distillation.alpha)
    history = fit_autoencoder(model, data.train, data.validation, settings, FitExtras(targets))
    selection = evaluate(
        data.episodes, _always(KerasReconstructor(model)), np.random.default_rng(seed)
    )
    return Trained(model, history, selection)


def _always(reconstructor: Reconstructor) -> Callable[[Experiment], Reconstructor]:
    return lambda _: reconstructor


def test_score(data: StudyData, reconstructor: Reconstructor, seed: int) -> Evaluation:
    return evaluate(data.experiments, _always(reconstructor), np.random.default_rng(seed))


@dataclass(frozen=True)
class StudyConfig:
    seeds: tuple[int, ...] = (0, 1, 2)
    reproduce_baseline: bool = True  # SKAB's own schedule, about 4 minutes per seed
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
    # A smaller int8 variant may ship if its synthetic F1 is at most this far below the float one.
    deploy_tolerance: float = 0.02


@dataclass(frozen=True)
class StudyResult:
    rows: list[ResultRow]
    deployed: ResultRow
    int8_models: dict[str, bytes]  # every converted candidate, by row name

    @property
    def deployed_model(self) -> bytes:
        return self.int8_models[self.deployed.name]


def _clone(model: Any) -> Any:
    copy = keras.models.clone_model(model)
    copy.set_weights(model.get_weights())
    return copy


def run_study(
    data: StudyData,
    config: StudyConfig,
    log: Callable[[str], None],
    on_row: Callable[[ResultRow], None],
) -> StudyResult:
    """Every stage of the study. `on_row` gets each result as soon as it exists."""
    rows: list[ResultRow] = []

    def add(row: ResultRow) -> None:
        rows.append(row)
        on_row(row)

    for seed in config.seeds if config.reproduce_baseline else ():
        baseline = skab_baseline(data.experiments, seed).summary()
        add(ResultRow("skab_conv_ae (per experiment)", Stage.BASELINE, seed, None, baseline))
        log(f"baseline seed {seed}: F1 {baseline['f1']}")

    teachers: dict[str, dict[int, Trained]] = {}
    for kind in ("gru_teacher", "transformer_teacher"):
        teachers[kind] = {}
        for seed in config.seeds:
            trained = train_global(data, kind, seed, config.teacher)
            teachers[kind][seed] = trained
            add(_row(kind, Stage.TEACHER, seed, trained, data))
            log(f"{kind} seed {seed}: synthetic F1 {trained.selection_f1:.3f}")
    teacher_kind = selection.best_by_mean(
        {kind: [t.selection_f1 for t in runs.values()] for kind, runs in teachers.items()}
    )
    log(f"teacher chosen on synthetic episodes: {teacher_kind}")

    students: dict[str, dict[int, Trained]] = {"plain": {}, "distilled": {}}
    for seed in config.seeds:
        students["plain"][seed] = train_global(data, "student", seed, config.student)
        add(_row("student", Stage.STUDENT, seed, students["plain"][seed], data))
        distillation = Distillation(teachers[teacher_kind][seed].model, config.distill_alpha)
        students["distilled"][seed] = train_global(
            data, "student", seed, config.student, distillation
        )
        add(
            _row(
                f"student distilled from {teacher_kind}",
                Stage.STUDENT,
                seed,
                students["distilled"][seed],
                data,
            )
        )
        log(
            f"students seed {seed}: plain {students['plain'][seed].selection_f1:.3f}, "
            f"distilled {students['distilled'][seed].selection_f1:.3f}"
        )
    variant = selection.best_by_mean(
        {name: [s.selection_f1 for s in runs.values()] for name, runs in students.items()}
    )
    best_seed = max(config.seeds, key=lambda s: students[variant][s].selection_f1)
    base = students[variant][best_seed]
    log(f"student chosen on synthetic episodes: {variant}, seed {best_seed}")

    candidates = _compressed_variants(data, base.model, config, log)
    for candidate in candidates:
        add(candidate.row)
    deployed = selection.deployment_choice(
        [c.row for c in candidates], base.selection_f1, config.deploy_tolerance
    )
    log(f"deployed: {deployed.name}")
    return StudyResult(rows, deployed, {c.row.name: c.model for c in candidates})


@dataclass(frozen=True)
class Candidate:
    row: ResultRow
    model: bytes


def _row(name: str, stage: Stage, seed: int, trained: Trained, data: StudyData) -> ResultRow:
    test = test_score(data, KerasReconstructor(trained.model), seed).summary()
    extra = {"parameters": int(trained.model.count_params())}
    return ResultRow(name, stage, seed, round(trained.selection_f1, 4), test, extra)


def _compressed_variants(
    data: StudyData, base: Any, config: StudyConfig, log: Callable[[str], None]
) -> list[Candidate]:
    keras_variants = {
        "int8 PTQ": base,
        "int8 QAT": compress.quantization_aware(
            _clone(base), data.train, data.validation, config.finetune
        ),
        f"pruned {config.magnitude_sparsity:.0%} + int8 PTQ": compress.magnitude_pruned(
            _clone(base), config.magnitude_sparsity, data.train, data.validation, config.finetune
        ),
    }
    narrower = compress.channel_pruned(base, config.structured_keep)
    fit_autoencoder(narrower, data.train, data.validation, config.finetune)
    wide, narrow = config.structured_keep
    keras_variants[f"channels {wide}/{narrow} + int8 PTQ"] = narrower

    probe = data.train[:: max(1, len(data.train) // 200)]
    candidates = []
    for name, model in keras_variants.items():
        tflite = compress.to_int8_tflite(model, data.train)
        arena = minimal_arena_bytes(tflite)
        tflm = TFLMReconstructor(tflite, label=name, arena_bytes=arena)
        selection = evaluate(data.episodes, _always(tflm), np.random.default_rng(0))
        extra: dict[str, object] = {
            "flash_bytes": len(tflite),
            "gzip_bytes": compress.gzip_bytes(tflite),
            "arena_bytes": arena,
            # A QAT model wraps its layers; its convolutions are the base model's.
            "macs": compress.multiply_accumulates(base if name == "int8 QAT" else model),
            "tflm_vs_litert_reference_differing_windows": int8_parity(tflite, probe, arena),
            "tflm_vs_litert_xnnpack_differing_windows": int8_parity(
                tflite, probe, arena, reference_kernels=False
            ),
            "probe_windows": len(probe),
        }
        row = ResultRow(
            name,
            Stage.INT8,
            None,
            round(selection.pooled.f1, 4),
            test_score(data, tflm, 0).summary(),
            extra,
        )
        log(f"{name}: synthetic F1 {row.selection_f1}, {len(tflite)} B, arena {arena} B")
        candidates.append(Candidate(row, tflite))
    return candidates


def capped(config: StudyConfig, epochs: int) -> StudyConfig:
    """The same study with every fit capped at `epochs`: a smoke run for CI."""

    def cap(settings: FitSettings) -> FitSettings:
        return replace(settings, epochs=min(settings.epochs, epochs))

    return replace(
        config,
        reproduce_baseline=False,
        student=cap(config.student),
        teacher=cap(config.teacher),
        finetune=cap(config.finetune),
    )
