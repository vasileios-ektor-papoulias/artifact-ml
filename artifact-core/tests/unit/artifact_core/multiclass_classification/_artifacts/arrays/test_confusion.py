import numpy as np
from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
)
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.arrays.confusion import ConfusionMatrix
from artifact_core.multiclass_classification._hyperparams.arrays.confusion import (
    ConfusionMatrixHyperparams,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
)

ARR_COUNTS = np.array([[1, 0, 1], [0, 1, 0], [0, 1, 0]])


def test_compute(
    resource_spec: ClassSpecProtocol, resources: MulticlassClassificationArtifactResources
) -> None:
    artifact = ConfusionMatrix(
        resource_spec=resource_spec,
        hyperparams=ConfusionMatrixHyperparams(
            normalization=ConfusionMatrixNormalizationStrategy.ALL
        ),
    )
    np.testing.assert_allclose(artifact.compute(resources=resources), ARR_COUNTS / 4)
