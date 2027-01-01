from abc import ABC
from dataclasses import dataclass
from typing import Self


@dataclass(frozen=True)
class ArtifactHyperparams(ABC):
    @classmethod
    def build(cls, *args, **kwargs) -> Self:
        return cls(*args, **kwargs)


@dataclass(frozen=True)
class NoArtifactHyperparams(ArtifactHyperparams):
    pass


NO_ARTIFACT_HYPERPARAMS = NoArtifactHyperparams()
