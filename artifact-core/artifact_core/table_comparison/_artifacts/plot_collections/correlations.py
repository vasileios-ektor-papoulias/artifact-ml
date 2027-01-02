import pandas as pd

from artifact_core._base.typing.artifact_result import PlotCollection
from artifact_core._libs.artifacts.table_comparison.correlations.heatmap_plotter import (
    CorrelationHeatmapPlotter,
)
from artifact_core.table_comparison._artifacts.base import TableComparisonPlotCollection
from artifact_core.table_comparison._hyperparams.plot_collections.correlations import (
    CorrelationHeatmapsHyperparams,
)
from artifact_core.table_comparison._registries.plot_collections import (
    TableComparisonPlotCollectionRegistry,
)
from artifact_core.table_comparison._types.plot_collections import TableComparisonPlotCollections


@TableComparisonPlotCollectionRegistry.register_artifact(
    artifact_type=TableComparisonPlotCollections.CORRELATION_HEATMAPS
)
class CorrelationHeatmaps(TableComparisonPlotCollection[CorrelationHeatmapsHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> PlotCollection:
        dict_plots = CorrelationHeatmapPlotter.get_correlation_heatmap_collection(
            categorical_correlation_type=self._hyperparams.categorical_association_type,
            continuous_correlation_type=self._hyperparams.continuous_association_type,
            dataset_real=dataset_real,
            dataset_synthetic=dataset_synthetic,
            cat_features=self._resource_spec.cat_features,
        )
        return dict_plots
