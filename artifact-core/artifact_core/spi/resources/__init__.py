from artifact_core._base.core.resource_spec import (
    NO_RESOURCE_SPEC,
    NoResourceSpec,
    ResourceSpecProtocol,
)
from artifact_core._base.core.resources import ArtifactResources
from artifact_core._domains.classification.resources import ClassificationArtifactResources
from artifact_core._domains.dataset_comparison.resources import DatasetComparisonArtifactResources
from artifact_core._domains.regression.resources import GenericRegressionArtifactResources

__all__ = [
    "NO_RESOURCE_SPEC",
    "NoResourceSpec",
    "ResourceSpecProtocol",
    "ArtifactResources",
    "ClassificationArtifactResources",
    "DatasetComparisonArtifactResources",
    "GenericRegressionArtifactResources",
]
