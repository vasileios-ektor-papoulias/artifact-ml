from matplotlib.figure import Figure

from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.artifacts.multiclass_classification.one_vs_rest.plotter import (
    OneVsRestCurvePlotter,
)
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core.multiclass_classification._artifacts.base import (
    MulticlassClassificationPlotCollection,
)
from artifact_core.multiclass_classification._registries.plot_collections import (
    MulticlassClassificationPlotCollectionRegistry,
)
from artifact_core.multiclass_classification._types.plot_collections import (
    MulticlassClassificationPlotCollections,
)


@MulticlassClassificationPlotCollectionRegistry.register_artifact(
    artifact_type=MulticlassClassificationPlotCollections.ROC_CURVES
)
class ROCCurvePlots(MulticlassClassificationPlotCollection[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> dict[str, Figure]:
        return OneVsRestCurvePlotter.plot_roc_curves(
            true=true_class_store.id_to_class_idx,
            probs=classification_results.id_to_probs,
            class_names=true_class_store.class_names,
        )


@MulticlassClassificationPlotCollectionRegistry.register_artifact(
    artifact_type=MulticlassClassificationPlotCollections.PR_CURVES
)
class PRCurvePlots(MulticlassClassificationPlotCollection[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> dict[str, Figure]:
        return OneVsRestCurvePlotter.plot_pr_curves(
            true=true_class_store.id_to_class_idx,
            probs=classification_results.id_to_probs,
            class_names=true_class_store.class_names,
        )
