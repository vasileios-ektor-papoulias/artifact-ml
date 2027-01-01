from dataclasses import dataclass
from typing import Literal

from artifact_core._domains.dataset_comparison.artifact import DatasetComparisonArtifactResources


@dataclass
class DummyDataset:
    x: float | Literal["invalid"]


DummyDatasetComparisonArtifactResources = DatasetComparisonArtifactResources[DummyDataset]
