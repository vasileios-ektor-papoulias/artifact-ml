from artifact_core._libs.artifacts.regression.residuals.stats_calculator import (
    ResidualStatsCalculator,
)
from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core.regression._artifacts.base import RegressionScoreCollection
from artifact_core.regression._hyperparams.score_collections.residuals import (
    AbsoluteErrorQuantilesHyperparams,
    ResidualStatsHyperparams,
    TrueValueBinsHyperparams,
)
from artifact_core.regression._registries.score_collections import RegressionScoreCollectionRegistry
from artifact_core.regression._types.score_collections import RegressionScoreCollections


@RegressionScoreCollectionRegistry.register_artifact(
    artifact_type=RegressionScoreCollections.RESIDUAL_STATS
)
class ResidualStats(RegressionScoreCollection[ResidualStatsHyperparams]):
    def _evaluate_regression(
        self, true_store: TargetStore, predicted_store: TargetStore
    ) -> dict[str, float]:
        stat_to_score = ResidualStatsCalculator.compute_stats(
            true=true_store.id_to_value,
            predicted=predicted_store.id_to_value,
            stats=self._hyperparams.stat_types,
        )
        return {stat.value: score for stat, score in stat_to_score.items()}


@RegressionScoreCollectionRegistry.register_artifact(
    artifact_type=RegressionScoreCollections.ABSOLUTE_ERROR_QUANTILES
)
class AbsoluteErrorQuantiles(RegressionScoreCollection[AbsoluteErrorQuantilesHyperparams]):
    def _evaluate_regression(
        self, true_store: TargetStore, predicted_store: TargetStore
    ) -> dict[str, float]:
        quantile_to_error = ResidualStatsCalculator.compute_absolute_error_quantiles(
            true=true_store.id_to_value,
            predicted=predicted_store.id_to_value,
            quantiles=self._hyperparams.quantiles,
        )
        return {str(quantile): error for quantile, error in quantile_to_error.items()}


@RegressionScoreCollectionRegistry.register_artifact(
    artifact_type=RegressionScoreCollections.MAE_BY_TRUE_VALUE_BIN
)
class MAEByTrueValueBin(RegressionScoreCollection[TrueValueBinsHyperparams]):
    def _evaluate_regression(
        self, true_store: TargetStore, predicted_store: TargetStore
    ) -> dict[str, float]:
        ls_mae = ResidualStatsCalculator.compute_mae_by_bin(
            true=true_store.id_to_value,
            predicted=predicted_store.id_to_value,
            n_bins=self._hyperparams.n_bins,
        )
        return {f"BIN_{number}": mae for number, mae in enumerate(ls_mae, start=1)}
