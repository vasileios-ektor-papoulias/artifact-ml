import numpy as np
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.array_collections.one_vs_rest import (
    PRCurveArrays,
    ROCCurveArrays,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
)


def test_compute_roc_curves(
    resource_spec: ClassSpecProtocol, resources: MulticlassClassificationArtifactResources
) -> None:
    artifact = ROCCurveArrays(resource_spec=resource_spec, hyperparams=NoArtifactHyperparams())
    result = artifact.compute(resources=resources)
    assert list(result) == ["A", "B", "C"]
    np.testing.assert_allclose(
        result["B"], [[0, 0, np.inf], [1 / 3, 0, 0.6], [1 / 3, 1, 0.5], [1, 1, 0.2]]
    )


def test_compute_pr_curves(
    resource_spec: ClassSpecProtocol, resources: MulticlassClassificationArtifactResources
) -> None:
    artifact = PRCurveArrays(resource_spec=resource_spec, hyperparams=NoArtifactHyperparams())
    result = artifact.compute(resources=resources)
    assert list(result) == ["A", "B", "C"]
    np.testing.assert_allclose(
        result["B"], [[1, 1 / 4, 0.2], [1, 1 / 2, 0.5], [0, 0, 0.6], [0, 1, np.inf]]
    )
