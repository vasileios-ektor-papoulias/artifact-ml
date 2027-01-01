from collections.abc import Callable, Iterator, Sequence
from typing import Any, Generic, TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.core.resources import ArtifactResources
from artifact_core._base.typing.artifact_result import ArtifactResult

ArtifactResourcesTContr = TypeVar(
    "ArtifactResourcesTContr", bound=ArtifactResources, contravariant=True
)
ArtifactResultTCov = TypeVar("ArtifactResultTCov", bound=ArtifactResult, covariant=True)
ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class ArtifactType(Generic[ArtifactResourcesTContr, ArtifactResultTCov, ArtifactHyperparamsT]):
    def __init__(self, *, hyperparams_class: type[ArtifactHyperparamsT]):
        self._hyperparams_class = hyperparams_class
        self._catalog: type[ArtifactCatalog] | None = None
        self._name: str | None = None

    @property
    def name(self) -> str:
        if self._name is None:
            raise ValueError(f"Artifact type in no catalog: {self!r}")
        return self._name

    @property
    def catalog(self) -> type[object]:
        if self._catalog is None:
            raise ValueError(f"Artifact type in no catalog: {self!r}")
        return self._catalog

    @property
    def hyperparams_class(self) -> type[ArtifactHyperparamsT]:
        return self._hyperparams_class

    def __set_name__(self, owner: type[object], name: str) -> None:
        if self._catalog is None and issubclass(owner, ArtifactCatalog):
            self._catalog = owner
            self._name = name

    def __reduce__(self) -> tuple[Callable[..., Any], tuple[type[object], str]]:
        # Artifact types are compared by identity, so they are pickled by name.
        return getattr, (self.catalog, self.name)

    def __repr__(self) -> str:
        if self._catalog is None:
            return f"{type(self).__name__}(hyperparams_class={self._hyperparams_class.__name__})"
        return f"{self._catalog.__name__}.{self._name}"


# A catalog holds artifact types of any resources, result and hyperparameters.
AnyArtifactType = ArtifactType[Any, Any, Any]


class ArtifactCatalog:
    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        cls._require_own_artifact_types()
        cls._require_distinct_names()

    @classmethod
    def get_artifact_types(cls) -> Sequence[AnyArtifactType]:
        return [
            artifact_type
            for catalog in reversed(cls.__mro__)
            for _, artifact_type in cls._iter_defined_in(catalog=catalog)
        ]

    @classmethod
    def _require_own_artifact_types(cls) -> None:
        for name, artifact_type in cls._iter_defined_in(catalog=cls):
            if artifact_type.catalog is not cls or artifact_type.name != name:
                raise ValueError(
                    f"Artifact type {cls.__name__}.{name} is already defined as {artifact_type!r}"
                )

    @classmethod
    def _require_distinct_names(cls) -> None:
        name_to_type: dict[str, AnyArtifactType] = {}
        for artifact_type in cls.get_artifact_types():
            taken_by = name_to_type.setdefault(artifact_type.name, artifact_type)
            if taken_by is not artifact_type:
                raise ValueError(
                    f"Artifact type name {artifact_type.name} in catalog {cls.__name__} "
                    f"is taken by {taken_by!r}"
                )

    @staticmethod
    def _iter_defined_in(
        catalog: type[object],
    ) -> Iterator[tuple[str, AnyArtifactType]]:
        for name, attribute in vars(catalog).items():
            if isinstance(attribute, ArtifactType):
                yield name, attribute
