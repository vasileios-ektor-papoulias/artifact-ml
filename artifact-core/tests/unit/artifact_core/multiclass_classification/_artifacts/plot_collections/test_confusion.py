import numpy as np
from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
)
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.plot_collections.confusion import (
    ConfusionMatrixPlots,
)
from artifact_core.multiclass_classification._hyperparams.array_collections.confusion import (
    ConfusionMatrixCollectionHyperparams,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
)

ARR_COUNTS = np.array([[1, 0, 1], [0, 1, 0], [0, 1, 0]])


def test_compute(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    resource_spec: ClassSpecProtocol,
    resources: MulticlassClassificationArtifactResources,
) -> None:
    artifact = ConfusionMatrixPlots(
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
    for name, expected in {"ALL": ARR_COUNTS / 4, "NONE": ARR_COUNTS}.items():
        image = result[name].axes[0].images[0]
        np.testing.assert_allclose(abs(np.asarray(image.get_array())), expected)
