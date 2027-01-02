import pandas as pd

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.table_comparison.projections.truncated_svd import (
    TruncatedSVDHyperparams,
    TruncatedSVDProjector,
)
from artifact_core.table_comparison._artifacts.base import TableComparisonArray
from artifact_core.table_comparison._hyperparams.plots.truncated_svd import (
    TruncatedSVDJuxtapositionPlotHyperparams,
)
from artifact_core.table_comparison._registries.arrays import TableComparisonArrayRegistry
from artifact_core.table_comparison._types.arrays import TableComparisonArrays


@TableComparisonArrayRegistry.register_artifact(
    artifact_type=TableComparisonArrays.TRUNCATED_SVD_JUXTAPOSITION
)
class TruncatedSVDJuxtapositionArray(
    TableComparisonArray[TruncatedSVDJuxtapositionPlotHyperparams]
):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> Array:
        projector_config = TruncatedSVDHyperparams(
            use_categorical=self._hyperparams.use_categorical,
        )
        projector = TruncatedSVDProjector.build(
            cat_features=self._resource_spec.cat_features,
            cts_features=self._resource_spec.cts_features,
            projector_config=projector_config,
        )
        return projector.compute_juxtaposition(
            dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
        )
