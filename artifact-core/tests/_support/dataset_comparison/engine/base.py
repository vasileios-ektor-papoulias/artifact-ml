from typing import TypeVar

from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core._domains.dataset_comparison.engine import DatasetComparisonEngine

from tests._support.dataset_comparison.resource_spec import DummyDatasetSpec
from tests._support.dataset_comparison.resources import DummyDataset

ScoreTypeT = TypeVar("ScoreTypeT", bound=ArtifactType)
ArrayTypeT = TypeVar("ArrayTypeT", bound=ArtifactType)
PlotTypeT = TypeVar("PlotTypeT", bound=ArtifactType)
ScoreCollectionTypeT = TypeVar("ScoreCollectionTypeT", bound=ArtifactType)
ArrayCollectionTypeT = TypeVar("ArrayCollectionTypeT", bound=ArtifactType)
PlotCollectionTypeT = TypeVar("PlotCollectionTypeT", bound=ArtifactType)

DummyDatasetComparisonEngineBase = DatasetComparisonEngine[
    DummyDataset,
    DummyDatasetSpec,
    ScoreTypeT,
    ArrayTypeT,
    PlotTypeT,
    ScoreCollectionTypeT,
    ArrayCollectionTypeT,
    PlotCollectionTypeT,
]
