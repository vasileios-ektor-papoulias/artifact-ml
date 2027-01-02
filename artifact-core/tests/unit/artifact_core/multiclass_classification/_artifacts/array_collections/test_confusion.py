import numpy as np
from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
)
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.array_collections.confusion import (
    ConfusionMatrixArrays,
)
from artifact_core.multiclass_classification._hyperparams.array_collections.confusion import (
    ConfusionMatrixCollectionHyperparams,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
)

ARR_COUNTS = np.array([[1, 0, 1], [0, 1, 0], [0, 1, 0]])


def test_compute(
    resource_spec: ClassSpecProtocol, resources: MulticlassClassificationArtifactResources
) -> None:
    artifact = ConfusionMatrixArrays(
        resource_spec=resource_spec,
        hyperparams=ConfusionMatrixCollectionHyperparams(
            normalization_types=[
                ConfusionMatrixNormalizationStrategy.ALL,
                ConfusionMatrixNormalizationStrategy.NONE,
            ]
        ),
    )
    result = artifact.compute(resources=resources)
    assert list(result) == ["ALL", "NONE"]
    np.testing.assert_allclose(result["ALL"], ARR_COUNTS / 4)
    np.testing.assert_allclose(result["NONE"], ARR_COUNTS)
