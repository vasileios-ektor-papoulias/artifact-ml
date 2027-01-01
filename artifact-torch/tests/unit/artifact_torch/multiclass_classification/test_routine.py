import pytest
from artifact_experiment.tracking import DataSplit
from artifact_torch._base.components.routines.routine import RoutineResources
from artifact_torch.multiclass_classification import (
    ClassificationParams,
    MulticlassClassificationRoutineData,
)
from pytest_mock import MockerFixture

from tests._support.multiclass_classifier import (
    CLASS_SPEC,
    ArgmaxClassifier,
    build_class_store,
)
from tests._support.routines import MulticlassAccuracyRoutine


def test_execute_valid() -> None:
    routine = MulticlassAccuracyRoutine.build(
        data={
            DataSplit.TRAIN: MulticlassClassificationRoutineData(
                true_class_store=build_class_store(class_names=["a", "b"]),
                classification_data=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            ),
            DataSplit.VALIDATION: MulticlassClassificationRoutineData(
                true_class_store=build_class_store(class_names=["a", "c"]),
                classification_data=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            ),
        },
        data_spec=CLASS_SPEC,
    )
    routine.execute(resources=RoutineResources(model=ArgmaxClassifier(), n_epochs_elapsed=2))
    assert routine.scores == {
        "ACCURACY_TRAIN": pytest.approx(1.0),
        "ACCURACY_VAL": pytest.approx(0.5),
    }
    assert routine.arrays["CONFUSION_MATRIX_TRAIN"].sum() == 2


def test_execute_valid_classifies_due_splits_only(mocker: MockerFixture) -> None:
    model = ArgmaxClassifier()
    classify = mocker.spy(obj=model, name="classify")
    routine = MulticlassAccuracyRoutine.build(
        data={
            DataSplit.TRAIN: MulticlassClassificationRoutineData(
                true_class_store=build_class_store(class_names=["a", "b"]),
                classification_data=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            ),
            DataSplit.VALIDATION: MulticlassClassificationRoutineData(
                true_class_store=build_class_store(class_names=["a", "c"]),
                classification_data=[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            ),
        },
        data_spec=CLASS_SPEC,
    )
    routine.execute(resources=RoutineResources(model=model, n_epochs_elapsed=1))
    classify.assert_called_once_with(
        data=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], params=ClassificationParams()
    )
    assert set(routine.scores) == {"ACCURACY_TRAIN"}
