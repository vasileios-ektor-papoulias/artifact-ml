from typing import TypeVar

from artifact_core._base.typing.artifact_result import ArtifactResult
from artifact_core._domains.dataset_comparison.registry import (
    DatasetComparisonArtifactRegistry,
)

from tests._support.dataset_comparison.resource_spec import DummyDatasetSpec
from tests._support.dataset_comparison.resources import DummyDataset

ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)

DummyDatasetComparisonRegistry = DatasetComparisonArtifactRegistry[
    DummyDataset, DummyDatasetSpec, ArtifactResultT
]
