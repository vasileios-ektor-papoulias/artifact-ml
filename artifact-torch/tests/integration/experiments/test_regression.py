import pytest
from artifact_experiment.tracking import DataSplit, InMemoryTrackingClient
from artifact_torch.regression import RegressionRoutineData

from tests._support.data import build_loader
from tests._support.experiments import RegressionErrorExperiment
from tests._support.regressor import TARGET_SPEC, ScalingRegressor, build_target_store


def test_run_valid() -> None:
    client = InMemoryTrackingClient.build(experiment_id="experiment", run_id="run")
    experiment = RegressionErrorExperiment.build(
        model=ScalingRegressor(weight=1.0),
        data_loaders={DataSplit.TRAIN: build_loader(features=[0.0], targets=[1.0])},
        artifact_routine_data={
            DataSplit.VALIDATION: RegressionRoutineData(
                true_store=build_target_store(values=[1.0, 2.0]), regression_data=[2.0, 4.0]
            )
        },
        artifact_routine_data_spec=TARGET_SPEC,
        tracking_client=client,
    )
    experiment.run()
    client.stop()
    assert experiment.epoch_scores["MAE_VAL"].isna().tolist() == [True, False]
    assert experiment.epoch_scores["LOSS_EPOCH"].iloc[0] == pytest.approx(1.0)
    assert client.run.scores["experiment/run/scores/MAE_VAL/1"] == pytest.approx(1.5)
    assert client.run.n_arrays == 1
