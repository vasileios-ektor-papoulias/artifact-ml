from pathlib import Path

import pytest
import torch

from tests._support.data import build_loader
from tests._support.models import LinearModel, PairInput, PairOutput
from tests._support.trainers import ScheduledTrainer, TwoEpochTrainer


class LosslessModel(LinearModel):
    def forward(self, model_input: PairInput, *args, **kwargs) -> PairOutput:
        return PairOutput(t_loss=None, t_out=model_input["t_features"])


def test_train_valid() -> None:
    model = LinearModel(weight=0.0)
    trainer = TwoEpochTrainer.build(
        model=model, train_loader=build_loader(features=[1.0], targets=[1.0])
    )
    assert trainer.n_epochs_elapsed == 0
    trainer.train()
    assert trainer.n_epochs_elapsed == 2
    # the gradient of (w - 1)^2 is 2(w - 1), so a step of 0.1 takes w from 0 to 0.2 to 0.36
    assert model.get_weight() == pytest.approx(0.36)
    assert not model.training


def test_train_valid_steps_scheduler_after_each_batch() -> None:
    trainer = ScheduledTrainer.build(model=LinearModel(), train_loader=build_loader(batch_size=1))
    trainer.train()
    assert trainer.scheduler is not None
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(0.1 * 0.5**8)


def test_train_raises() -> None:
    trainer = TwoEpochTrainer.build(model=LosslessModel(), train_loader=build_loader())
    with pytest.raises(AssertionError):
        trainer.train()


def test_device_valid() -> None:
    train_loader = build_loader()
    trainer = TwoEpochTrainer.build(model=LinearModel(), train_loader=train_loader)
    assert trainer.train_loader is train_loader
    assert trainer.device == torch.device("cpu")
    trainer.device = torch.device("meta")
    assert trainer.device == torch.device("meta")


def test_load_checkpoint_valid(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.pth"
    source = TwoEpochTrainer.build(model=LinearModel(weight=3.0), train_loader=build_loader())
    source.training_state.export(path=path)
    model = LinearModel(weight=1.0)
    trainer = TwoEpochTrainer.build(model=model, train_loader=build_loader())
    trainer.load_checkpoint(path=path)
    assert model.get_weight() == 3.0
    assert trainer.n_epochs_elapsed == 0
