import pandas as pd

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.table_comparison.correlations.calculator import (
    CorrelationCalculator,
)
from artifact_core.table_comparison._artifacts.base import TableComparisonArray
from artifact_core.table_comparison._hyperparams.plots.correlations import (
    CorrelationHeatmapJuxtapositionPlotHyperparams,
)
from artifact_core.table_comparison._registries.arrays import TableComparisonArrayRegistry
from artifact_core.table_comparison._types.arrays import TableComparisonArrays


@TableComparisonArrayRegistry.register_artifact(
    artifact_type=TableComparisonArrays.CORRELATION_HEATMAP_JUXTAPOSITION
)
class CorrelationHeatmapJuxtapositionArray(
    TableComparisonArray[CorrelationHeatmapJuxtapositionPlotHyperparams]
):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> Array:
        return CorrelationCalculator.compute_juxtaposition(
            categorical_correlation_type=self._hyperparams.categorical_association_type,
            continuous_correlation_type=self._hyperparams.continuous_association_type,
            dataset_real=dataset_real,
            dataset_synthetic=dataset_synthetic,
            cat_features=self._resource_spec.cat_features,
        )
