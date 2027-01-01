import pytest
from artifact_torch._base.components.routines.routine import RoutineResources

from tests._support.data import build_batch
from tests._support.models import LinearModel, PairInput
from tests._support.routines import EmptyTrainDiagnosticsRoutine, FullTrainDiagnosticsRoutine


@pytest.fixture
def batch() -> PairInput:
    return build_batch(features=[1.0], targets=[2.0])


def test_execute_valid(batch: PairInput) -> None:
    model = LinearModel(weight=4.0)
    routine = FullTrainDiagnosticsRoutine.build()
    assert routine.attach(model=model, n_epochs_elapsed=0)
    model.backpropagate(model_input=batch)
    routine.execute(resources=RoutineResources(model=model, n_epochs_elapsed=1))
    assert routine.scores == {
        "LOSS_EPOCH": pytest.approx(4.0),
        "OUTPUT_MEAN_EPOCH": pytest.approx(4.0),
        "GRADIENT_NORM_EPOCH": pytest.approx(4.0),
    }


def test_execute_valid_without_plans(batch: PairInput) -> None:
    model = LinearModel()
    routine = EmptyTrainDiagnosticsRoutine.build()
    assert not routine.attach(model=model, n_epochs_elapsed=1)
    model(batch)
    routine.execute(resources=RoutineResources(model=model, n_epochs_elapsed=1))
    assert routine.scores == {}
