import numpy as np
import pytest
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.array_collections.one_vs_rest import (
    PRCurveArrays,
    ROCCurveArrays,
)
from artifact_core.multiclass_classification._artifacts.base import (
    MulticlassClassificationArrayCollection,
    MulticlassClassificationPlotCollection,
)
from artifact_core.multiclass_classification._artifacts.plot_collections.one_vs_rest import (
    PRCurvePlots,
    ROCCurvePlots,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResources,
)


@pytest.mark.parametrize(
    "plot_class, array_class", [(ROCCurvePlots, ROCCurveArrays), (PRCurvePlots, PRCurveArrays)]
)
def test_compute(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    resource_spec: ClassSpecProtocol,
    resources: MulticlassClassificationArtifactResources,
    plot_class: type[MulticlassClassificationPlotCollection[NoArtifactHyperparams]],
    array_class: type[MulticlassClassificationArrayCollection[NoArtifactHyperparams]],
) -> None:
    hyperparams = NoArtifactHyperparams()
    plots = plot_class(resource_spec=resource_spec, hyperparams=hyperparams).compute(
        resources=resources
    )
    arrays = array_class(resource_spec=resource_spec, hyperparams=hyperparams).compute(
        resources=resources
    )
    assert list(plots) == list(arrays) == ["A", "B", "C"]
    for class_name, plot in plots.items():
        line = plot.axes[0].lines[0]
        np.testing.assert_allclose(
            np.asarray(line.get_xydata(), dtype=float), arrays[class_name][:, :2]
        )
