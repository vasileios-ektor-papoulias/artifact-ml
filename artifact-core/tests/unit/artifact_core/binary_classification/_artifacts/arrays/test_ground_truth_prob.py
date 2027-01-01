import numpy as np
from artifact_core._base.core.hyperparams import NO_ARTIFACT_HYPERPARAMS
from artifact_core._libs.artifacts.classification.ground_truth_prob.pdf_calculator import (
    GroundTruthProbPDFCalculator,
)
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core.binary_classification._artifacts.arrays.ground_truth_prob import (
    GroundTruthProbPDFArray,
)
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResources
from pytest_mock import MockerFixture


def test_compute(
    mocker: MockerFixture,
    resource_spec: BinaryClassSpecProtocol,
    resources: BinaryClassificationArtifactResources,
) -> None:
    fake_array = np.array([[1.0, 2.0]])
    patch_compute = mocker.patch.object(
        target=GroundTruthProbPDFCalculator, attribute="compute", return_value=fake_array
    )
    artifact = GroundTruthProbPDFArray(
        resource_spec=resource_spec, hyperparams=NO_ARTIFACT_HYPERPARAMS
    )
    result = artifact.compute(resources=resources)
    patch_compute.assert_called_once_with(
        true_class_store=resources.true_class_store,
        classification_results=resources.classification_results,
    )
    assert result is fake_array
