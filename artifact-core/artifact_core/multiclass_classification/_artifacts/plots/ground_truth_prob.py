from matplotlib.figure import Figure

from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.artifacts.shared.ground_truth_prob.plotter import GroundTruthProbPDFPlotter
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core.multiclass_classification._artifacts.base import MulticlassClassificationPlot
from artifact_core.multiclass_classification._registries.plots import (
    MulticlassClassificationPlotRegistry,
)
from artifact_core.multiclass_classification._types.plots import MulticlassClassificationPlots


@MulticlassClassificationPlotRegistry.register_artifact(
    artifact_type=MulticlassClassificationPlots.GROUND_TRUTH_PROB_PDF
)
class GroundTruthProbPDFPlot(MulticlassClassificationPlot[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> Figure:
        return GroundTruthProbPDFPlotter.plot(
            true_class_store=true_class_store, classification_results=classification_results
        )
