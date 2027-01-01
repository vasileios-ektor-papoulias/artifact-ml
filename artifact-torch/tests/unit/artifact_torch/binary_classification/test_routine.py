import pytest
from artifact_experiment.tracking import DataSplit
from artifact_torch._base.components.routines.routine import RoutineResources
from artifact_torch.binary_classification import BinaryClassificationRoutineData
from pytest_mock import MockerFixture

from tests._support.classifier import (
    CLASS_SPEC,
    Threshold,
    ThresholdClassifier,
    build_class_store,
)
from tests._support.routines import AccuracyRoutine


def test_execute_valid() -> None:
    routine = AccuracyRoutine.build(
        data={
            DataSplit.TRAIN: BinaryClassificationRoutineData(
                true_class_store=build_class_store(class_names=["yes", "no"]),
                classification_data=[1.0, -1.0],
            ),
            DataSplit.VALIDATION: BinaryClassificationRoutineData(
                true_class_store=build_class_store(class_names=["yes", "yes"]),
                classification_data=[1.0, -1.0],
            ),
        },
        data_spec=CLASS_SPEC,
    )
    routine.execute(resources=RoutineResources(model=ThresholdClassifier(), n_epochs_elapsed=2))
    assert routine.scores == {
        "ACCURACY_TRAIN": pytest.approx(1.0),
        "ACCURACY_VAL": pytest.approx(0.5),
    }
    assert routine.arrays["CONFUSION_MATRIX_TRAIN"].sum() == 2


def test_execute_valid_classifies_due_splits_only(mocker: MockerFixture) -> None:
    model = ThresholdClassifier()
    classify = mocker.spy(obj=model, name="classify")
    routine = AccuracyRoutine.build(
        data={
            DataSplit.TRAIN: BinaryClassificationRoutineData(
                true_class_store=build_class_store(class_names=["yes", "no"]),
                classification_data=[1.0, -1.0],
            ),
            DataSplit.VALIDATION: BinaryClassificationRoutineData(
                true_class_store=build_class_store(class_names=["yes", "yes"]),
                classification_data=[2.0, -2.0],
            ),
        },
        data_spec=CLASS_SPEC,
    )
    routine.execute(resources=RoutineResources(model=model, n_epochs_elapsed=1))
    classify.assert_called_once_with(data=[1.0, -1.0], params=Threshold(threshold=0.0))
    assert set(routine.scores) == {"ACCURACY_TRAIN"}
