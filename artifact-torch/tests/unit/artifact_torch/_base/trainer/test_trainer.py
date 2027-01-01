from math import nan
from pathlib import Path

import pytest
import torch
from artifact_experiment.tracking import DataSplit

from tests._support.data import build_loader
from tests._support.file_writer import CheckpointRecorder
from tests._support.models import LinearModel
from tests._support.routines import (
    EverySecondEpochDiagnosticsRoutine,
    LossDiagnosticsRoutine,
    ValidationLossRoutine,
)
from tests._support.trainers import (
    EveryEpochCheckpointTrainer,
    FullTrainer,
    TwoEpochTrainer,
    UntrackableTrainer,
)


def test_train_valid() -> None:
    writer = CheckpointRecorder()
    model = LinearModel(weight=0.0)
    trainer = FullTrainer.build(
        model=model,
        train_loader=build_loader(features=[1.0], targets=[1.0]),
        train_diagnostics_routine=LossDiagnosticsRoutine.build(),
        loader_routine=ValidationLossRoutine.build(
            data_loaders={DataSplit.VALIDATION: build_loader(features=[1.0], targets=[1.0])}
        ),
        file_writer=writer,
    )
    trainer.train()
    # steps of 0.1 and 0.05 along 2(w - 1) take w from 0 to 0.2 to 0.28
    assert trainer.epoch_scores["LOSS_EPOCH"].tolist() == pytest.approx([1.0, 0.64])
    assert trainer.epoch_scores["LOSS_VAL"].tolist() == pytest.approx([0.64, 0.5184])
    assert trainer.latest_model_state["linear.weight"].item() == pytest.approx(0.28)
    assert trainer.best_model_state is not None
    assert trainer.best_model_state["linear.weight"].item() == pytest.approx(0.28)
    assert list(writer.checkpoints) == ["TRAINING_CHECKPOINTS/EPOCH_2.pth"]
    checkpoint = writer.checkpoints["TRAINING_CHECKPOINTS/EPOCH_2.pth"]
    assert checkpoint["model_state"]["linear.weight"].item() == pytest.approx(0.28)


def test_load_checkpoint_valid_continues_the_count_of_epochs(tmp_path: Path) -> None:
    writer = CheckpointRecorder()
    source = EveryEpochCheckpointTrainer.build(
        model=LinearModel(weight=0.0),
        train_loader=build_loader(features=[1.0], targets=[1.0]),
        file_writer=writer,
    )
    source.train()
    path = tmp_path / "checkpoint.pth"
    torch.save(writer.checkpoints["TRAINING_CHECKPOINTS/EPOCH_1.pth"], path)
    model = LinearModel(weight=0.0)
    trainer = EveryEpochCheckpointTrainer.build(
        model=model, train_loader=build_loader(features=[1.0], targets=[1.0])
    )
    trainer.load_checkpoint(path=path)
    assert trainer.n_epochs_elapsed == 1
    trainer.train()
    assert trainer.n_epochs_elapsed == 2
    # one epoch before the checkpoint and one after it
    assert model.get_weight() == pytest.approx(0.36)


def test_train_valid_with_diagnostics_every_second_epoch() -> None:
    trainer = TwoEpochTrainer.build(
        model=LinearModel(weight=0.0),
        train_loader=build_loader(features=[1.0], targets=[1.0]),
        train_diagnostics_routine=EverySecondEpochDiagnosticsRoutine.build(),
        loader_routine=ValidationLossRoutine.build(
            data_loaders={DataSplit.VALIDATION: build_loader(features=[1.0], targets=[10.0])}
        ),
    )
    trainer.train()
    # a step of 0.1 along 2(w - 1) takes w from 0 to 0.2 before the second epoch
    assert trainer.epoch_scores["LOSS_EPOCH"].tolist() == pytest.approx([nan, 0.64], nan_ok=True)


def test_train_valid_without_routines() -> None:
    writer = CheckpointRecorder()
    trainer = TwoEpochTrainer.build(
        model=LinearModel(), train_loader=build_loader(), file_writer=writer
    )
    trainer.train()
    assert trainer.epoch_scores.empty
    assert trainer.best_model_state is None
    assert writer.checkpoints == {}


def test_train_raises_without_criterion() -> None:
    trainer = UntrackableTrainer.build(model=LinearModel(), train_loader=build_loader())
    with pytest.raises(AssertionError):
        trainer.train()
