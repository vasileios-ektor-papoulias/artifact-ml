import numpy as np
import pytest
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.arrays.ground_truth_prob import (
    GroundTruthProbPDFArray,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
)


def test_compute(
    resource_spec: ClassSpecProtocol, resources: MulticlassClassificationArtifactResources
) -> None:
    artifact = GroundTruthProbPDFArray(
        resource_spec=resource_spec, hyperparams=NoArtifactHyperparams()
    )
    series, left, right, density, _ = artifact.compute(resources=resources).T
    assert set(series) == {0}
    assert (left[0], right[-1]) == pytest.approx((0.2, 0.7))
    assert np.sum((right - left) * density) == pytest.approx(1)
