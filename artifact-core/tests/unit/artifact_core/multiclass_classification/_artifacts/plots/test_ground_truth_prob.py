import numpy as np
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.arrays.ground_truth_prob import (
    GroundTruthProbPDFArray,
)
from artifact_core.multiclass_classification._artifacts.plots.ground_truth_prob import (
    GroundTruthProbPDFPlot,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
)
from matplotlib.patches import Rectangle


def test_compute(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    resource_spec: ClassSpecProtocol,
    resources: MulticlassClassificationArtifactResources,
) -> None:
    hyperparams = NoArtifactHyperparams()
    plot = GroundTruthProbPDFPlot(resource_spec=resource_spec, hyperparams=hyperparams)
    array = GroundTruthProbPDFArray(resource_spec=resource_spec, hyperparams=hyperparams)
    bars = plot.compute(resources=resources).axes[0].patches
    _, left, _, density, _ = array.compute(resources=resources).T
    assert all(isinstance(bar, Rectangle) for bar in bars)
    np.testing.assert_allclose(
        [(bar.get_x(), bar.get_height()) for bar in bars if isinstance(bar, Rectangle)],
        np.column_stack([left, density]),
    )
