from typing import Generic, TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class ArtifactKey(Generic[ArtifactHyperparamsT]):
    def __init__(self, hyperparams_class: type[ArtifactHyperparamsT]):
        self._hyperparams_class = hyperparams_class

    @property
    def hyperparams_class(self) -> type[ArtifactHyperparamsT]:
        return self._hyperparams_class
