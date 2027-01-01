import json

import pytest
from artifact_core.binary_classification import BinaryClassSpec
from artifact_experiment._base.primitives.data_split import DataSplit
from artifact_experiment._base.tracking.backend.client import TrackingClient
from pytest_mock import MockerFixture

from tests._support.plans.binary_classification import EmptyBinaryClassificationPlan
from tests._support.tracking.file_writer import RecordingFileWriter

SPEC = BinaryClassSpec(class_names=["no", "yes"], positive_class="yes", label_name="label")


@pytest.mark.parametrize(
    "data_split, expected_name",
    [(None, "CLASSIFICATION_RESULTS"), (DataSplit.TRAIN, "CLASSIFICATION_RESULTS_TRAIN")],
)
def test_execute_classifier_evaluation_valid(
    mocker: MockerFixture, data_split: DataSplit | None, expected_name: str
) -> None:
    client = mocker.Mock(spec_set=TrackingClient)
    client.queue.file_writer = RecordingFileWriter()
    plan = EmptyBinaryClassificationPlan.create(resource_spec=SPEC, tracking_client=client)
    plan.execute_classifier_evaluation(
        true={0: "yes", 1: "no"},
        predicted={0: "no", 1: "no"},
        probs_pos={0: 0.25, 1: 0.125},
        data_split=data_split,
    )
    assert len(client.queue.file_writer.records) == 1
    name, filename, content = client.queue.file_writer.records[0]
    assert (name, filename) == (expected_name, f"{expected_name}.json")
    assert json.loads(content) == {
        "0": {"true": "yes", "predicted": "no", "prob_pos": pytest.approx(0.25)},
        "1": {"true": "no", "predicted": "no", "prob_pos": pytest.approx(0.125)},
    }


def test_execute_classifier_evaluation_valid_without_client() -> None:
    plan = EmptyBinaryClassificationPlan.create(resource_spec=SPEC)
    plan.execute_classifier_evaluation(true={0: "yes"}, predicted={0: "no"})
    assert plan.scores == {}
