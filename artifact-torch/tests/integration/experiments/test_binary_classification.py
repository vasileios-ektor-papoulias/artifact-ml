import pytest
from artifact_experiment.tracking import DataSplit, InMemoryTrackingClient
from artifact_torch.binary_classification import BinaryClassificationRoutineData

from tests._support.classifier import CLASS_SPEC, ThresholdClassifier, build_class_store
from tests._support.data import build_loader
from tests._support.experiments import ClassificationExperiment


def test_run_valid() -> None:
    client = InMemoryTrackingClient.build(experiment_id="experiment", run_id="run")
    experiment = ClassificationExperiment.build(
        model=ThresholdClassifier(weight=1.0),
        data_loaders={DataSplit.TRAIN: build_loader(features=[1.0], targets=[2.0])},
        artifact_routine_data={
            DataSplit.VALIDATION: BinaryClassificationRoutineData(
                true_class_store=build_class_store(class_names=["yes", "no", "no", "no"]),
                classification_data=[1.0, 2.0, -1.0, -2.0],
            )
        },
        artifact_routine_data_spec=CLASS_SPEC,
        tracking_client=client,
    )
    experiment.run()
    client.stop()
    assert experiment.epoch_scores["ACCURACY_VAL"].isna().tolist() == [True, False]
    assert experiment.epoch_scores["LOSS_EPOCH"].iloc[0] == pytest.approx(1.0)
    root = "experiment/run"
    assert client.run.scores[f"{root}/scores/ACCURACY_VAL/1"] == pytest.approx(0.75)
    assert client.run.n_arrays == 1
