from typing import TypeVar

import pandas as pd

from artifact_core._base.typing.artifact_result import ArtifactResult
from artifact_core._domains.dataset_comparison.registry import DatasetComparisonArtifactRegistry
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol

ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)


TableComparisonArtifactRegistry = DatasetComparisonArtifactRegistry[
    pd.DataFrame, TabularDataSpecProtocol, ArtifactResultT
]
