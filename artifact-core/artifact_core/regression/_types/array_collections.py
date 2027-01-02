from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import ArrayCollection
from artifact_core.regression._resources import RegressionArtifactResourcesBase

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class RegressionArrayCollectionType(
    ArtifactType[RegressionArtifactResourcesBase, ArrayCollection, ArtifactHyperparamsT]
): ...


class RegressionArrayCollections(ArtifactCatalog): ...
