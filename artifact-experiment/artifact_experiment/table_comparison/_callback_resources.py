from dataclasses import dataclass
from typing import Self

import pandas as pd
from artifact_core.table_comparison.spi import TableComparisonArtifactResources

from artifact_experiment._domains.dataset_comparison.callback_resources import (
    DatasetComparisonCallbackResources,
)


@dataclass(frozen=True)
class TableComparisonCallbackResources(DatasetComparisonCallbackResources[pd.DataFrame]):
    @classmethod
    def build(
        cls,
        dataset_real: pd.DataFrame,
        dataset_synthetic: pd.DataFrame,
    ) -> Self:
        artifact_resources = TableComparisonArtifactResources(
            dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
        )
        callback_resources = cls(artifact_resources=artifact_resources)
        return callback_resources
