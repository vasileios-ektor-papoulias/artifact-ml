from artifact_core._base.primitives.artifact_key import ArtifactKey
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core.binary_classification._hyperparams.plot_collections import (
    ConfusionMatrixPlotCollectionHyperparams,
    ScoreDistributionPlotsHyperparams,
    ThresholdVariationCurvesHyperparams,
)


class BinaryClassificationPlotCollectionType(ArtifactType):
    CONFUSION_MATRIX_PLOTS = ArtifactKey(hyperparams_class=ConfusionMatrixPlotCollectionHyperparams)
    THRESHOLD_VARIATION_CURVES = ArtifactKey(hyperparams_class=ThresholdVariationCurvesHyperparams)
    SCORE_PDF_PLOTS = ArtifactKey(hyperparams_class=ScoreDistributionPlotsHyperparams)
