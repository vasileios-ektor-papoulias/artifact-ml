from pathlib import Path

import pytest
import torch
from artifact_torch._base.trainer.training_state import TrainingState
from torch import optim

from tests._support.models import LinearModel


def build_state(
    weight: float = 1.0, lr: float = 0.1, with_scheduler: bool = True
) -> TrainingState[LinearModel]:
    model = LinearModel(weight=weight)
    optimizer = optim.SGD(params=model.parameters(), lr=lr)
    scheduler = (
        optim.lr_scheduler.StepLR(optimizer=optimizer, step_size=3) if with_scheduler else None
    )
    return TrainingState(model=model, optimizer=optimizer, scheduler=scheduler)


@pytest.mark.parametrize("with_scheduler", [True, False])
def test_load_checkpoint_valid(with_scheduler: bool) -> None:
    source = build_state(weight=3.0, lr=0.5, with_scheduler=with_scheduler)
    checkpoint = source.serialize()
    assert ("scheduler_state" in checkpoint) is with_scheduler
    target = build_state(weight=1.0, lr=0.1, with_scheduler=with_scheduler)
    target.load_checkpoint(checkpoint=checkpoint)
    assert target.model.get_weight() == 3.0
    assert target.optimizer.param_groups[0]["lr"] == 0.5
    assert (target.scheduler is not None) is with_scheduler


@pytest.mark.parametrize("as_string", [True, False])
def test_load_valid(tmp_path: Path, as_string: bool) -> None:
    path = tmp_path / "checkpoint.pth"
    build_state(weight=3.0).export(path=str(path) if as_string else path)
    target = build_state(weight=1.0)
    target.load(path=path, map_location=torch.device("cpu"))
    assert target.model.get_weight() == 3.0


def test_export_raises(tmp_path: Path) -> None:
    state = build_state()
    with pytest.raises(ValueError, match="Invalid file extension: .txt. Expected '.pth'"):
        state.export(path=tmp_path / "checkpoint.txt")


def test_init_raises_with_foreign_optimizer() -> None:
    optimizer = optim.SGD(params=LinearModel().parameters())
    with pytest.raises(ValueError, match="Optimizer not properly tied to model params."):
        TrainingState(model=LinearModel(), optimizer=optimizer, scheduler=None)


def test_init_raises_with_foreign_scheduler() -> None:
    model = LinearModel()
    optimizer = optim.SGD(params=model.parameters())
    scheduler = optim.lr_scheduler.StepLR(
        optimizer=optim.SGD(params=model.parameters()), step_size=1
    )
    with pytest.raises(ValueError, match="Scheduler not properly tied to optimizer."):
        TrainingState(model=model, optimizer=optimizer, scheduler=scheduler)
