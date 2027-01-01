import pytest
from artifact_experiment.tracking import DataSplit
from artifact_torch._base.components.routines.routine import RoutineResources

from tests._support.data import build_loader
from tests._support.models import LinearModel
from tests._support.routines import (
    EverySecondEpochLoaderRoutine,
    FullLoaderRoutine,
    ValidationLossRoutine,
)


def test_execute_valid() -> None:
    model = LinearModel(weight=1.0)
    routine = FullLoaderRoutine.build(
        data_loaders={
            DataSplit.TRAIN: build_loader(features=[1.0, 1.0], targets=[2.0, 2.0]),
            DataSplit.VALIDATION: build_loader(features=[1.0, 1.0], targets=[4.0, 4.0]),
        }
    )
    model.train()
    routine.execute(resources=RoutineResources(model=model, n_epochs_elapsed=1))
    assert not model.training
    assert routine.scores == {
        "LOSS_TRAIN": pytest.approx(1.0),
        "OUTPUT_MEAN_TRAIN": pytest.approx(1.0),
        "LOSS_VAL": pytest.approx(9.0),
        "OUTPUT_MEAN_VAL": pytest.approx(1.0),
    }


@pytest.mark.parametrize("n_epochs_elapsed, expected", [(1, []), (2, ["LOSS_TRAIN"])])
def test_execute_valid_runs_model_when_a_callback_is_due(
    n_epochs_elapsed: int, expected: list[str]
) -> None:
    model = LinearModel()
    routine = EverySecondEpochLoaderRoutine.build(data_loaders={DataSplit.TRAIN: build_loader()})
    model.train()
    routine.execute(resources=RoutineResources(model=model, n_epochs_elapsed=n_epochs_elapsed))
    assert list(routine.scores) == expected
    assert model.training is (expected == [])


@pytest.mark.parametrize(
    "data_split, expected", [(DataSplit.TRAIN, []), (DataSplit.VALIDATION, ["LOSS_VAL"])]
)
def test_execute_valid_with_plan_for_one_split(data_split: DataSplit, expected: list[str]) -> None:
    routine = ValidationLossRoutine.build(data_loaders={data_split: build_loader()})
    routine.execute(resources=RoutineResources(model=LinearModel(), n_epochs_elapsed=1))
    assert list(routine.scores) == expected
