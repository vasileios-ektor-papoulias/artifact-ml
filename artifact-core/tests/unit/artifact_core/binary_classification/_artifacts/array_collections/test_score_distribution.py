import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.binary_classification.score_distribution.partitioner import (
    BinarySampleSplit,
)
from artifact_core._libs.artifacts.binary_classification.score_distribution.pdf_calculator import (
    ScorePDFCalculator,
)
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core.binary_classification._artifacts.array_collections.score_distribution import (
    ScorePDFArrays,
)
from artifact_core.binary_classification._hyperparams.plot_collections.score_distribution import (
    ScoreDistributionPlotsHyperparams,
)
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResources
from pytest_mock import MockerFixture


@pytest.fixture
def hyperparams() -> ScoreDistributionPlotsHyperparams:
    return ScoreDistributionPlotsHyperparams(
        split_types=[BinarySampleSplit.POSITIVE, BinarySampleSplit.NEGATIVE]
    )


def test_compute(
    mocker: MockerFixture,
    resource_spec: BinaryClassSpecProtocol,
    true_class_store: BinaryClassStore,
    classification_results: BinaryClassificationResults,
    hyperparams: ScoreDistributionPlotsHyperparams,
) -> None:
    fake_arrays: dict[BinarySampleSplit, Array] = {
        BinarySampleSplit.POSITIVE: np.array([[1.0, 2.0]]),
        BinarySampleSplit.NEGATIVE: np.array([[1.0, 2.0]]),
    }
    patch_compute = mocker.patch.object(
        target=ScorePDFCalculator,
        attribute="compute_multiple",
        return_value=fake_arrays,
    )
    artifact = ScorePDFArrays(resource_spec=resource_spec, hyperparams=hyperparams)
    resources = BinaryClassificationArtifactResources.from_stores(
        true_class_store=true_class_store,
        classification_results=classification_results,
    )
    result = artifact.compute(resources=resources)
    patch_compute.assert_called_once_with(
        id_to_is_pos=true_class_store.id_to_is_positive,
        id_to_prob_pos=classification_results.id_to_prob_pos,
        splits=hyperparams.split_types,
    )
    expected = {split_type.value: array for split_type, array in fake_arrays.items()}
    assert result == expected
