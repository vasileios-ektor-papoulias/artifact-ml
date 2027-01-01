from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.artifacts.shared.ground_truth_prob.stats_calculator import (
    GroundTruthProbStatsCalculator,
)
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core._libs.tools.calculators.descriptive_stats_calculator import DescriptiveStatistic
from artifact_core.multiclass_classification._artifacts.base import MulticlassClassificationScore
from artifact_core.multiclass_classification._registries.scores import (
    MulticlassClassificationScoreRegistry,
)
from artifact_core.multiclass_classification._types.scores import MulticlassClassificationScores


@MulticlassClassificationScoreRegistry.register_artifact(
    artifact_type=MulticlassClassificationScores.GROUND_TRUTH_PROB_MEAN
)
class GroundTruthProbMean(MulticlassClassificationScore[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return GroundTruthProbStatsCalculator.compute(
            stat=DescriptiveStatistic.MEAN,
            true_class_store=true_class_store,
            classification_results=classification_results,
        )


@MulticlassClassificationScoreRegistry.register_artifact(
    artifact_type=MulticlassClassificationScores.GROUND_TRUTH_PROB_STD
)
class GroundTruthProbSTD(MulticlassClassificationScore[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return GroundTruthProbStatsCalculator.compute(
            stat=DescriptiveStatistic.STD,
            true_class_store=true_class_store,
            classification_results=classification_results,
        )


@MulticlassClassificationScoreRegistry.register_artifact(
    artifact_type=MulticlassClassificationScores.GROUND_TRUTH_PROB_VARIANCE
)
class GroundTruthProbVariance(MulticlassClassificationScore[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return GroundTruthProbStatsCalculator.compute(
            stat=DescriptiveStatistic.VARIANCE,
            true_class_store=true_class_store,
            classification_results=classification_results,
        )


@MulticlassClassificationScoreRegistry.register_artifact(
    artifact_type=MulticlassClassificationScores.GROUND_TRUTH_PROB_MEDIAN
)
class GroundTruthProbMedian(MulticlassClassificationScore[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return GroundTruthProbStatsCalculator.compute(
            stat=DescriptiveStatistic.MEDIAN,
            true_class_store=true_class_store,
            classification_results=classification_results,
        )


@MulticlassClassificationScoreRegistry.register_artifact(
    artifact_type=MulticlassClassificationScores.GROUND_TRUTH_PROB_FIRST_QUARTILE
)
class GroundTruthProbFirstQuartile(MulticlassClassificationScore[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return GroundTruthProbStatsCalculator.compute(
            stat=DescriptiveStatistic.Q1,
            true_class_store=true_class_store,
            classification_results=classification_results,
        )


@MulticlassClassificationScoreRegistry.register_artifact(
    artifact_type=MulticlassClassificationScores.GROUND_TRUTH_PROB_THIRD_QUARTILE
)
class GroundTruthProbThirdQuartile(MulticlassClassificationScore[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return GroundTruthProbStatsCalculator.compute(
            stat=DescriptiveStatistic.Q3,
            true_class_store=true_class_store,
            classification_results=classification_results,
        )


@MulticlassClassificationScoreRegistry.register_artifact(
    artifact_type=MulticlassClassificationScores.GROUND_TRUTH_PROB_MIN
)
class GroundTruthProbMin(MulticlassClassificationScore[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return GroundTruthProbStatsCalculator.compute(
            stat=DescriptiveStatistic.MIN,
            true_class_store=true_class_store,
            classification_results=classification_results,
        )


@MulticlassClassificationScoreRegistry.register_artifact(
    artifact_type=MulticlassClassificationScores.GROUND_TRUTH_PROB_MAX
)
class GroundTruthProbMax(MulticlassClassificationScore[NoArtifactHyperparams]):
    def _evaluate_classification(
        self,
        true_class_store: MulticlassClassStore,
        classification_results: MulticlassClassificationResults,
    ) -> float:
        return GroundTruthProbStatsCalculator.compute(
            stat=DescriptiveStatistic.MAX,
            true_class_store=true_class_store,
            classification_results=classification_results,
        )
