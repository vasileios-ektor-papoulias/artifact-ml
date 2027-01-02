from collections.abc import Mapping
from typing import Any

import pytest
from artifact_core._base.core.hyperparams import (
    NO_ARTIFACT_HYPERPARAMS,
    ArtifactHyperparams,
    NoArtifactHyperparams,
)
from artifact_core._base.primitives.artifact_type import ArtifactCatalog
from artifact_core._base.typing.artifact_result import Score
from pytest_mock import MockerFixture

from tests._support.base.artifacts.base import DummyArtifact
from tests._support.base.artifacts.scores.alternative import AlternativeRegistryArtifact
from tests._support.base.artifacts.scores.custom import CustomScoreArtifact, CustomScores
from tests._support.base.artifacts.scores.dummy import DummyScoreArtifact
from tests._support.base.artifacts.scores.no_hyperparams import NoHyperparamsArtifact
from tests._support.base.artifacts.scores.unregistered import UnregisteredArtifact
from tests._support.base.hyperparams.scores import CustomScoreHyperparams, DummyScoreHyperparams
from tests._support.base.registries.base import DummyArtifactRegistry
from tests._support.base.registries.scores import (
    AlternativeDummyScoreRegistry,
    DummyScoreRegistry,
    InvalidParamDummyScoreRegistry,
    MissingParamDummyScoreRegistry,
)
from tests._support.base.resource_spec import DummyResourceSpec
from tests._support.base.types.scores import DummyScores, DummyScoreType


class NewScores(ArtifactCatalog):
    FIRST = DummyScoreType(hyperparams_class=NoArtifactHyperparams)
    SECOND = DummyScoreType(hyperparams_class=NoArtifactHyperparams)


@pytest.mark.parametrize(
    "artifact_registry, artifact_type, resource_spec, "
    + "expected_artifact_class, expected_hyperparams",
    [
        (
            DummyScoreRegistry,
            DummyScores.DUMMY_SCORE_ARTIFACT,
            DummyResourceSpec(scale=1),
            DummyScoreArtifact,
            DummyScoreHyperparams(adjust_scale=True),
        ),
        (
            DummyScoreRegistry,
            DummyScores.DUMMY_SCORE_ARTIFACT,
            DummyResourceSpec(scale=10),
            DummyScoreArtifact,
            DummyScoreHyperparams(adjust_scale=True),
        ),
        (
            DummyScoreRegistry,
            DummyScores.NO_HYPERPARAMS_ARTIFACT,
            DummyResourceSpec(scale=1),
            NoHyperparamsArtifact,
            NO_ARTIFACT_HYPERPARAMS,
        ),
        (
            AlternativeDummyScoreRegistry,
            DummyScores.IN_ALTERNATIVE_REGISTRY,
            DummyResourceSpec(scale=1),
            AlternativeRegistryArtifact,
            NO_ARTIFACT_HYPERPARAMS,
        ),
        (
            DummyScoreRegistry,
            CustomScores.CUSTOM_SCORE_ARTIFACT,
            DummyResourceSpec(scale=1),
            CustomScoreArtifact,
            CustomScoreHyperparams(result=0),
        ),
    ],
)
def test_get(
    artifact_registry: type[DummyArtifactRegistry[Score]],
    artifact_type: DummyScoreType[Any],
    resource_spec: DummyResourceSpec,
    expected_artifact_class: type[DummyArtifact[Any, Score]],
    expected_hyperparams: ArtifactHyperparams,
) -> None:
    artifact = artifact_registry.get(artifact_type=artifact_type, resource_spec=resource_spec)
    assert isinstance(artifact, expected_artifact_class)
    assert artifact.resource_spec == resource_spec
    assert artifact.hyperparams == expected_hyperparams


@pytest.mark.parametrize(
    "artifact_registry",
    [
        DummyScoreRegistry,
        AlternativeDummyScoreRegistry,
        MissingParamDummyScoreRegistry,
        InvalidParamDummyScoreRegistry,
    ],
)
def test_get_with_hyperparams(artifact_registry: type[DummyArtifactRegistry[Score]]) -> None:
    hyperparams = DummyScoreHyperparams(adjust_scale=False)
    artifact = artifact_registry.get(
        artifact_type=DummyScores.DUMMY_SCORE_ARTIFACT,
        resource_spec=DummyResourceSpec(scale=1),
        hyperparams=hyperparams,
    )
    assert isinstance(artifact, DummyScoreArtifact)
    assert artifact.hyperparams is hyperparams


def test_get_reads_configurations_only_without_hyperparams(mocker: MockerFixture) -> None:
    class Registry(DummyArtifactRegistry[Score]):
        @classmethod
        def _get_artifact_configurations(cls) -> Mapping[str, Mapping[str, Any]]:
            return read_configurations()

    read_configurations = mocker.Mock(return_value={"DUMMY_SCORE_ARTIFACT": {"adjust_scale": True}})
    Registry.register_artifact(artifact_type=DummyScores.DUMMY_SCORE_ARTIFACT)(DummyScoreArtifact)
    resource_spec = DummyResourceSpec(scale=1)

    Registry.get(
        artifact_type=DummyScores.DUMMY_SCORE_ARTIFACT,
        resource_spec=resource_spec,
        hyperparams=DummyScoreHyperparams(adjust_scale=False),
    )
    read_configurations.assert_not_called()

    for _ in range(2):
        artifact = Registry.get(
            artifact_type=DummyScores.DUMMY_SCORE_ARTIFACT, resource_spec=resource_spec
        )
        assert artifact.hyperparams == DummyScoreHyperparams(adjust_scale=True)
    read_configurations.assert_called_once_with()


@pytest.mark.parametrize(
    "artifact_registry, artifact_type",
    [
        (DummyScoreRegistry, DummyScores.IN_ALTERNATIVE_REGISTRY),
        (DummyScoreRegistry, DummyScores.NOT_REGISTERED),
        (AlternativeDummyScoreRegistry, CustomScores.CUSTOM_SCORE_ARTIFACT),
    ],
)
def test_get_unregistered_artifact(
    artifact_registry: type[DummyArtifactRegistry[Score]], artifact_type: DummyScoreType[Any]
) -> None:
    with pytest.raises(ValueError, match=f"^Artifact {artifact_type.name} not registered$"):
        artifact_registry.get(artifact_type=artifact_type, resource_spec=DummyResourceSpec(scale=1))


@pytest.mark.parametrize(
    "artifact_registry, expected_error_message",
    [
        (
            AlternativeDummyScoreRegistry,
            "Missing config for hyperparams type DummyScoreHyperparams",
        ),
        (MissingParamDummyScoreRegistry, "Error instantiating 'DummyScoreHyperparams'"),
        (InvalidParamDummyScoreRegistry, "Error instantiating 'DummyScoreHyperparams'"),
    ],
)
def test_get_with_invalid_config(
    artifact_registry: type[DummyArtifactRegistry[Score]], expected_error_message: str
) -> None:
    with pytest.raises(ValueError, match=f"^{expected_error_message}"):
        artifact_registry.get(
            artifact_type=DummyScores.DUMMY_SCORE_ARTIFACT,
            resource_spec=DummyResourceSpec(scale=1),
        )


def test_register_artifact() -> None:
    class Registry(DummyArtifactRegistry[Score]):
        @classmethod
        def _get_artifact_configurations(cls) -> Mapping[str, Mapping[str, Any]]:
            return {}

    class OtherRegistry(Registry): ...

    registration = Registry.register_artifact(artifact_type=NewScores.FIRST)
    assert registration(artifact_class=UnregisteredArtifact) is UnregisteredArtifact
    Registry.register_artifact(artifact_type=NewScores.SECOND)(artifact_class=NoHyperparamsArtifact)

    resource_spec = DummyResourceSpec(scale=5)
    first = Registry.get(artifact_type=NewScores.FIRST, resource_spec=resource_spec)
    second = Registry.get(artifact_type=NewScores.SECOND, resource_spec=resource_spec)
    assert isinstance(first, UnregisteredArtifact)
    assert isinstance(second, NoHyperparamsArtifact)
    with pytest.raises(ValueError, match="^Artifact FIRST not registered$"):
        OtherRegistry.get(artifact_type=NewScores.FIRST, resource_spec=resource_spec)


def test_register_another_class_for_an_artifact_type() -> None:
    with pytest.warns(
        UserWarning,
        match="^Artifact already registered for DummyScores.NO_HYPERPARAMS_ARTIFACT$",
    ) as caught_warnings:

        @DummyScoreRegistry.register_artifact(artifact_type=DummyScores.NO_HYPERPARAMS_ARTIFACT)
        class Another(DummyArtifact[NoArtifactHyperparams, float]): ...  # pyright: ignore[reportUnusedClass]

    assert caught_warnings[0].filename == __file__
    artifact = DummyScoreRegistry.get(
        artifact_type=DummyScores.NO_HYPERPARAMS_ARTIFACT, resource_spec=DummyResourceSpec(scale=1)
    )
    assert isinstance(artifact, NoHyperparamsArtifact)


def test_get_reads_the_configurations_of_a_subclass() -> None:
    class Registry(DummyArtifactRegistry[Score]):
        @classmethod
        def _get_artifact_configurations(cls) -> Mapping[str, Mapping[str, Any]]:
            return {"DUMMY_SCORE_ARTIFACT": {"adjust_scale": True}}

    def get_hyperparams(registry: type[DummyArtifactRegistry[Score]]) -> ArtifactHyperparams:
        registry.register_artifact(artifact_type=DummyScores.DUMMY_SCORE_ARTIFACT)(
            DummyScoreArtifact
        )
        return registry.get(
            artifact_type=DummyScores.DUMMY_SCORE_ARTIFACT,
            resource_spec=DummyResourceSpec(scale=1),
        ).hyperparams

    assert get_hyperparams(registry=Registry) == DummyScoreHyperparams(adjust_scale=True)

    class SubRegistry(Registry):
        @classmethod
        def _get_artifact_configurations(cls) -> Mapping[str, Mapping[str, Any]]:
            return {"DUMMY_SCORE_ARTIFACT": {"adjust_scale": False}}

    assert get_hyperparams(registry=SubRegistry) == DummyScoreHyperparams(adjust_scale=False)


def test_get_raises_on_configured_artifacts_that_are_not_registered() -> None:
    class Registry(DummyArtifactRegistry[Score]):
        @classmethod
        def _get_artifact_configurations(cls) -> Mapping[str, Mapping[str, Any]]:
            return {"DUMMY_SCORE_ARTIFACT": {"adjust_scale": True}, "DUMMY_SCOR": {}}

    Registry.register_artifact(artifact_type=DummyScores.DUMMY_SCORE_ARTIFACT)(DummyScoreArtifact)
    with pytest.raises(ValueError, match=r"not registered with Registry: \['DUMMY_SCOR'\]"):
        Registry.get(
            artifact_type=DummyScores.DUMMY_SCORE_ARTIFACT, resource_spec=DummyResourceSpec(scale=1)
        )


def test_get_from_a_subclass_with_the_configurations_of_its_parent() -> None:
    class Registry(DummyScoreRegistry): ...

    Registry.register_artifact(artifact_type=NewScores.FIRST)(artifact_class=UnregisteredArtifact)
    artifact = Registry.get(artifact_type=NewScores.FIRST, resource_spec=DummyResourceSpec(scale=1))
    assert isinstance(artifact, UnregisteredArtifact)
