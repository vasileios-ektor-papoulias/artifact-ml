import numpy as np
import pytest
from artifact_core._base.core.hyperparams import NO_ARTIFACT_HYPERPARAMS, NoArtifactHyperparams
from artifact_core._libs.artifacts.binary_classification.threshold_variation.curves import (
    ThresholdVariationCurveCalculator,
    ThresholdVariationCurveType,
)
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core.binary_classification._artifacts.arrays.threshold_variation import (
    DETCurveArray,
    PRCurveArray,
    PrecisionThresholdCurveArray,
    RecallThresholdCurveArray,
    ROCCurveArray,
)
from artifact_core.binary_classification._artifacts.base import BinaryClassificationArray
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResources
from pytest_mock import MockerFixture


@pytest.mark.parametrize(
    "artifact_class, curve_type",
    [
        (ROCCurveArray, ThresholdVariationCurveType.ROC),
        (PRCurveArray, ThresholdVariationCurveType.PR),
        (DETCurveArray, ThresholdVariationCurveType.DET),
        (RecallThresholdCurveArray, ThresholdVariationCurveType.RECALL_THRESHOLD),
        (PrecisionThresholdCurveArray, ThresholdVariationCurveType.PRECISION_THRESHOLD),
    ],
)
def test_compute(
    mocker: MockerFixture,
    resource_spec: BinaryClassSpecProtocol,
    true_class_store: BinaryClassStore,
    classification_results: BinaryClassificationResults,
    artifact_class: type[BinaryClassificationArray[NoArtifactHyperparams]],
    curve_type: ThresholdVariationCurveType,
) -> None:
    fake_array = np.array([[1.0, 2.0]])
    patch_compute = mocker.patch.object(
        target=ThresholdVariationCurveCalculator,
        attribute="compute",
        return_value=fake_array,
    )
    artifact = artifact_class(resource_spec=resource_spec, hyperparams=NO_ARTIFACT_HYPERPARAMS)
    resources = BinaryClassificationArtifactResources.from_stores(
        true_class_store=true_class_store,
        classification_results=classification_results,
    )
    result = artifact.compute(resources=resources)
    patch_compute.assert_called_once_with(
        curve_type=curve_type,
        true=true_class_store.id_to_is_positive,
        probs=classification_results.id_to_prob_pos,
    )
    assert result is fake_array
