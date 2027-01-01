import pandas as pd

from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.table_comparison.pdf.calculator import TabularPDFCalculator
from artifact_core.table_comparison._artifacts.base import TableComparisonArray
from artifact_core.table_comparison._registries.arrays import TableComparisonArrayRegistry
from artifact_core.table_comparison._types.arrays import TableComparisonArrays


@TableComparisonArrayRegistry.register_artifact(artifact_type=TableComparisonArrays.PDF)
class PDFArray(TableComparisonArray[NoArtifactHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> Array:
        return TabularPDFCalculator.compute_combined(
            seq_datasets=[dataset_real, dataset_synthetic],
            features_order=self._resource_spec.features,
            cts_features=self._resource_spec.cts_features,
            cat_features=self._resource_spec.cat_features,
            cat_unique_map=self._resource_spec.cat_unique_map,
        )
