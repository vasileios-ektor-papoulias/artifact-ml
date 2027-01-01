from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.typing.artifact_result import ArtifactResult
from artifact_core._domains.dataset_comparison.artifact import DatasetComparisonArtifact

from tests._support.dataset_comparison.resource_spec import DummyDatasetSpec
from tests._support.dataset_comparison.resources import DummyDataset

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)
ArtifactResultT = TypeVar("ArtifactResultT", bound=ArtifactResult)

DummyDatasetComparisonArtifact = DatasetComparisonArtifact[
    DummyDataset, DummyDatasetSpec, ArtifactHyperparamsT, ArtifactResultT
]
