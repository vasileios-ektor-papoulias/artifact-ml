import pandas as pd

from artifact_core._base.typing.artifact_result import Score
from artifact_core._libs.artifacts.table_comparison.correlations.calculator import (
    CorrelationCalculator,
)
from artifact_core.table_comparison._artifacts.base import TableComparisonScore
from artifact_core.table_comparison._hyperparams.scores.correlation import (
    CorrelationDistanceScoreHyperparams,
)
from artifact_core.table_comparison._registries.scores import TableComparisonScoreRegistry
from artifact_core.table_comparison._types.scores import TableComparisonScores


@TableComparisonScoreRegistry.register_artifact(
    artifact_type=TableComparisonScores.CORRELATION_DISTANCE
)
class CorrelationDistanceScore(TableComparisonScore[CorrelationDistanceScoreHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> Score:
        pairwise_correlation_distance = CorrelationCalculator.compute_correlation_distance(
            categorical_correlation_type=self._hyperparams.categorical_association_type,
            continuous_correlation_type=self._hyperparams.continuous_association_type,
            distance_metric=self._hyperparams.vector_distance_metric,
            dataset_real=dataset_real,
            dataset_synthetic=dataset_synthetic,
            cat_features=self._resource_spec.cat_features,
        )
        return pairwise_correlation_distance
