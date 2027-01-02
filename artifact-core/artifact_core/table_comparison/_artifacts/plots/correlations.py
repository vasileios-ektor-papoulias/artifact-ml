import pandas as pd

from artifact_core._base.typing.artifact_result import Plot
from artifact_core._libs.artifacts.table_comparison.correlations.heatmap_plotter import (
    CorrelationHeatmapPlotter,
)
from artifact_core.table_comparison._artifacts.base import (
    TableComparisonPlot,
)
from artifact_core.table_comparison._hyperparams.plots.correlations import (
    CorrelationHeatmapJuxtapositionPlotHyperparams,
)
from artifact_core.table_comparison._registries.plots import TableComparisonPlotRegistry
from artifact_core.table_comparison._types.plots import TableComparisonPlots


@TableComparisonPlotRegistry.register_artifact(
    artifact_type=TableComparisonPlots.CORRELATION_HEATMAP_JUXTAPOSITION
)
class CorrelationHeatmapJuxtapositionPlot(
    TableComparisonPlot[CorrelationHeatmapJuxtapositionPlotHyperparams]
):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> Plot:
        plot = CorrelationHeatmapPlotter.get_combined_correlation_heatmaps(
            categorical_correlation_type=self._hyperparams.categorical_association_type,
            continuous_correlation_type=self._hyperparams.continuous_association_type,
            dataset_real=dataset_real,
            dataset_synthetic=dataset_synthetic,
            cat_features=self._resource_spec.cat_features,
        )
        return plot
