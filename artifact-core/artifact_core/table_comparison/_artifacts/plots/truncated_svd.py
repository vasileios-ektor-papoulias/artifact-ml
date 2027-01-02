import pandas as pd

from artifact_core._base.typing.artifact_result import Plot
from artifact_core._libs.artifacts.table_comparison.projections.truncated_svd import (
    TruncatedSVDHyperparams,
    TruncatedSVDProjector,
)
from artifact_core.table_comparison._artifacts.base import TableComparisonPlot
from artifact_core.table_comparison._hyperparams.plots.truncated_svd import (
    TruncatedSVDJuxtapositionPlotHyperparams,
)
from artifact_core.table_comparison._registries.plots import TableComparisonPlotRegistry
from artifact_core.table_comparison._types.plots import TableComparisonPlots


@TableComparisonPlotRegistry.register_artifact(
    artifact_type=TableComparisonPlots.TRUNCATED_SVD_JUXTAPOSITION
)
class TruncatedSVDJuxtapositionPlot(TableComparisonPlot[TruncatedSVDJuxtapositionPlotHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> Plot:
        projector_config = TruncatedSVDHyperparams(
            use_categorical=self._hyperparams.use_categorical
        )
        projector = TruncatedSVDProjector.build(
            cat_features=self._resource_spec.cat_features,
            cts_features=self._resource_spec.cts_features,
            projector_config=projector_config,
        )
        plot = projector.produce_projection_comparison_plot(
            dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
        )
        return plot
