import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array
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
from artifact_core.binary_classification._artifacts.array_collections.threshold_variation import (
    ThresholdVariationCurveArrays,
)
from artifact_core.binary_classification._hyperparams.plot_collections.threshold_variation import (
    ThresholdVariationCurvesHyperparams,
)
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResources
from pytest_mock import MockerFixture


@pytest.fixture
def hyperparams() -> ThresholdVariationCurvesHyperparams:
    return ThresholdVariationCurvesHyperparams(
        curve_types=[ThresholdVariationCurveType.ROC, ThresholdVariationCurveType.PR]
    )


def test_compute(
    mocker: MockerFixture,
    resource_spec: BinaryClassSpecProtocol,
    true_class_store: BinaryClassStore,
    classification_results: BinaryClassificationResults,
    hyperparams: ThresholdVariationCurvesHyperparams,
) -> None:
    fake_arrays: dict[ThresholdVariationCurveType, Array] = {
        ThresholdVariationCurveType.ROC: np.array([[1.0, 2.0]]),
        ThresholdVariationCurveType.PR: np.array([[1.0, 2.0]]),
    }
    patch_compute = mocker.patch.object(
        target=ThresholdVariationCurveCalculator,
        attribute="compute_multiple",
        return_value=fake_arrays,
    )
    artifact = ThresholdVariationCurveArrays(resource_spec=resource_spec, hyperparams=hyperparams)
    resources = BinaryClassificationArtifactResources.from_stores(
        true_class_store=true_class_store,
        classification_results=classification_results,
    )
    result = artifact.compute(resources=resources)
    patch_compute.assert_called_once_with(
        curve_types=hyperparams.curve_types,
        true=true_class_store.id_to_is_positive,
        probs=classification_results.id_to_prob_pos,
    )
    expected = {curve_type.value: array for curve_type, array in fake_arrays.items()}
    assert result == expected
