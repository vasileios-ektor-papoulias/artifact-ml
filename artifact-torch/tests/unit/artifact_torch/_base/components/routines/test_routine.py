from artifact_torch._base.components.routines.routine import RoutineResources

from tests._support.data import build_batch
from tests._support.models import LinearModel
from tests._support.routines import FullTrainDiagnosticsRoutine


def test_results_valid_merge_plans() -> None:
    model = LinearModel()
    routine = FullTrainDiagnosticsRoutine.build()
    routine.attach(model=model, n_epochs_elapsed=1)
    model.backpropagate(model_input=build_batch(features=[1.0], targets=[2.0]))
    routine.execute(resources=RoutineResources(model=model, n_epochs_elapsed=1))
    assert set(routine.scores) == {"LOSS_EPOCH", "OUTPUT_MEAN_EPOCH", "GRADIENT_NORM_EPOCH"}
    assert list(routine.arrays) == ["OUTPUT_ARRAY_EPOCH"]
    assert list(routine.plots) == ["OUTPUT_PLOT_EPOCH"]
    assert list(routine.score_collections) == ["OUTPUT_RANGE_EPOCH"]
    assert list(routine.array_collections) == ["OUTPUT_ARRAYS_EPOCH"]
    assert list(routine.plot_collections) == ["OUTPUT_PLOTS_EPOCH"]
    routine.clear_cache()
    assert routine.scores == {}
    assert routine.arrays == {}
