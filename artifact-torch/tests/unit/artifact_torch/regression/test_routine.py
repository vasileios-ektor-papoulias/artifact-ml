from artifact_experiment.tracking import DataSplit
from artifact_torch._base.components.routines.routine import RoutineResources
from artifact_torch.regression import RegressionParams, RegressionRoutineData
from pytest_mock import MockerFixture

from tests._support.regressor import TARGET_SPEC, ScalingRegressor, build_target_store
from tests._support.routines import RegressionErrorRoutine


def test_execute_valid() -> None:
    routine = RegressionErrorRoutine.build(
        data={
            DataSplit.TRAIN: RegressionRoutineData(
                true_store=build_target_store(values=[1.0, 2.0]), regression_data=[1.0, 2.0]
            ),
            DataSplit.VALIDATION: RegressionRoutineData(
                true_store=build_target_store(values=[1.0, 2.0]), regression_data=[2.0, 2.0]
            ),
        },
        data_spec=TARGET_SPEC,
    )
    routine.execute(resources=RoutineResources(model=ScalingRegressor(), n_epochs_elapsed=2))
    assert routine.scores == {"MAE_TRAIN": 0, "MAE_VAL": 0.5}
    assert routine.arrays["PREDICTED_VS_TRUE_VAL"].tolist() == [[1, 2], [2, 2]]


def test_execute_valid_predicts_due_splits_only(mocker: MockerFixture) -> None:
    model = ScalingRegressor()
    predict = mocker.spy(obj=model, name="predict")
    routine = RegressionErrorRoutine.build(
        data={
            DataSplit.TRAIN: RegressionRoutineData(
                true_store=build_target_store(values=[1.0, 2.0]), regression_data=[1.0, 2.0]
            ),
            DataSplit.VALIDATION: RegressionRoutineData(
                true_store=build_target_store(values=[1.0, 2.0]), regression_data=[2.0, 2.0]
            ),
        },
        data_spec=TARGET_SPEC,
    )
    routine.execute(resources=RoutineResources(model=model, n_epochs_elapsed=1))
    predict.assert_called_once_with(data=[1.0, 2.0], params=RegressionParams())
    assert set(routine.scores) == {"MAE_TRAIN"}
