import pandas as pd

from artifact_core._base.typing.artifact_result import ArrayCollection
from artifact_core._libs.artifacts.table_comparison.correlations.calculator import (
    CorrelationCalculator,
)
from artifact_core.table_comparison._artifacts.base import TableComparisonArrayCollection
from artifact_core.table_comparison._hyperparams.plot_collections.correlations import (
    CorrelationHeatmapsHyperparams,
)
from artifact_core.table_comparison._registries.array_collections import (
    TableComparisonArrayCollectionRegistry,
)
from artifact_core.table_comparison._types.array_collections import TableComparisonArrayCollections


@TableComparisonArrayCollectionRegistry.register_artifact(
    artifact_type=TableComparisonArrayCollections.CORRELATION_HEATMAPS
)
class CorrelationHeatmapArrays(TableComparisonArrayCollection[CorrelationHeatmapsHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> ArrayCollection:
        dict_arrays = CorrelationCalculator.compute_collection(
            categorical_correlation_type=self._hyperparams.categorical_association_type,
            continuous_correlation_type=self._hyperparams.continuous_association_type,
            dataset_real=dataset_real,
            dataset_synthetic=dataset_synthetic,
            cat_features=self._resource_spec.cat_features,
        )
        return {panel.value: array for panel, array in dict_arrays.items()}
