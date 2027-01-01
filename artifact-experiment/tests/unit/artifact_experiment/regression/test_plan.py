import json

import pytest
from artifact_core.regression import TargetSpec
from artifact_experiment._base.primitives.data_split import DataSplit
from artifact_experiment._base.tracking.backend.client import TrackingClient
from pytest_mock import MockerFixture

from tests._support.plans.regression import EmptyRegressionPlan
from tests._support.tracking.file_writer import RecordingFileWriter

SPEC = TargetSpec(target_name="MaxHR")


@pytest.mark.parametrize(
    "data_split, expected_name",
    [(None, "REGRESSION_RESULTS"), (DataSplit.TRAIN, "REGRESSION_RESULTS_TRAIN")],
)
def test_execute_regression_evaluation_valid(
    mocker: MockerFixture, data_split: DataSplit | None, expected_name: str
) -> None:
    client = mocker.Mock(spec_set=TrackingClient)
    client.queue.file_writer = RecordingFileWriter()
    plan = EmptyRegressionPlan.create(resource_spec=SPEC, tracking_client=client)
    plan.execute_regression_evaluation(
        true={0: 1.0, 1: 2.0},
        predicted={0: 1.5, 1: 2.5},
        data_split=data_split,
    )
    assert len(client.queue.file_writer.records) == 1
    name, filename, content = client.queue.file_writer.records[0]
    assert (name, filename) == (expected_name, f"{expected_name}.json")
    assert json.loads(content) == {
        "0": {"true": 1.0, "predicted": 1.5},
        "1": {"true": 2.0, "predicted": 2.5},
    }


def test_execute_regression_evaluation_valid_without_client() -> None:
    plan = EmptyRegressionPlan.create(resource_spec=SPEC)
    plan.execute_regression_evaluation(true={0: 1.0}, predicted={0: 2.0})
    assert plan.scores == {}
