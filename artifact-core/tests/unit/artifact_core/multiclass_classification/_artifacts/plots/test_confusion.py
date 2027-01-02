import numpy as np
from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
)
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.plots.confusion import ConfusionMatrixPlot
from artifact_core.multiclass_classification._hyperparams.arrays.confusion import (
    ConfusionMatrixHyperparams,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
)


def test_compute(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    resource_spec: ClassSpecProtocol,
    resources: MulticlassClassificationArtifactResources,
) -> None:
    artifact = ConfusionMatrixPlot(
        resource_spec=resource_spec,
        hyperparams=ConfusionMatrixHyperparams(
            normalization=ConfusionMatrixNormalizationStrategy.ALL
        ),
    )
    ax = artifact.compute(resources=resources).axes[0]
    assert [label.get_text() for label in ax.get_xticklabels()] == ["A", "B", "C"]
    np.testing.assert_allclose(
        abs(np.asarray(ax.images[0].get_array())),
        [[0.25, 0, 0.25], [0, 0.25, 0], [0, 0.25, 0]],
    )
