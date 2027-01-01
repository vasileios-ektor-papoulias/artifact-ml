import json

import pytest
from artifact_core.multiclass_classification import ClassSpec
from artifact_experiment._base.primitives.data_split import DataSplit
from artifact_experiment._base.tracking.backend.client import TrackingClient
from pytest_mock import MockerFixture

from tests._support.plans.multiclass_classification import EmptyMulticlassClassificationPlan
from tests._support.tracking.file_writer import RecordingFileWriter

SPEC = ClassSpec(class_names=["a", "b", "c"], label_name="label")


@pytest.mark.parametrize(
    "data_split, expected_name",
    [(None, "CLASSIFICATION_RESULTS"), (DataSplit.TRAIN, "CLASSIFICATION_RESULTS_TRAIN")],
)
def test_execute_classifier_evaluation_valid(
    mocker: MockerFixture, data_split: DataSplit | None, expected_name: str
) -> None:
    client = mocker.Mock(spec_set=TrackingClient)
    client.queue.file_writer = RecordingFileWriter()
    plan = EmptyMulticlassClassificationPlan.create(resource_spec=SPEC, tracking_client=client)
    plan.execute_classifier_evaluation(
        true={0: "a", 1: "c"},
        predicted={0: "b", 1: "a"},
        probs={0: [0.25, 0.625, 0.125], 1: [0.5, 0.25, 0.25]},
        data_split=data_split,
    )
    assert len(client.queue.file_writer.records) == 1
    name, filename, content = client.queue.file_writer.records[0]
    assert (name, filename) == (expected_name, f"{expected_name}.json")
    assert json.loads(content) == {
        "0": {"true": "a", "predicted": "b", "probs": {"a": 0.25, "b": 0.625, "c": 0.125}},
        "1": {"true": "c", "predicted": "a", "probs": {"a": 0.5, "b": 0.25, "c": 0.25}},
    }


def test_execute_classifier_evaluation_valid_without_client() -> None:
    plan = EmptyMulticlassClassificationPlan.create(resource_spec=SPEC)
    plan.execute_classifier_evaluation(true={0: "a"}, predicted={0: "b"})
    assert plan.scores == {}
