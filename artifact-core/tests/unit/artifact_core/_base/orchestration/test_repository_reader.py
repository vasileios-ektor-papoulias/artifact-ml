import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pytest
from artifact_core._base.core.artifact import Artifact
from artifact_core._base.core.hyperparams import (
    NO_ARTIFACT_HYPERPARAMS,
    ArtifactHyperparams,
    NoArtifactHyperparams,
)
from artifact_core._base.orchestration.repository import ArtifactRepository
from artifact_core._base.orchestration.repository_reader import ArtifactRepositoryReader
from artifact_core._base.primitives.artifact_type import ArtifactCatalog
from artifact_core._base.typing.artifact_result import Score

from tests._support.base.artifacts.scores.custom import CustomScoreArtifact, CustomScores
from tests._support.base.artifacts.scores.dummy import DummyScoreArtifact
from tests._support.base.artifacts.scores.no_hyperparams import NoHyperparamsArtifact
from tests._support.base.hyperparams.scores import CustomScoreHyperparams, DummyScoreHyperparams
from tests._support.base.resource_spec import DummyResourceSpec
from tests._support.base.resources import DummyArtifactResources
from tests._support.base.types.scores import DummyScores, DummyScoreType

Repository = ArtifactRepository[DummyArtifactResources, Score, DummyResourceSpec]


@dataclass(frozen=True)
class ExtendedDummyScoreHyperparams(DummyScoreHyperparams):
    comment: str


class NamesakeScores(ArtifactCatalog):
    DUMMY_SCORE_ARTIFACT = DummyScoreType(hyperparams_class=DummyScoreHyperparams)


@pytest.fixture
def artifact_repository() -> Repository:
    return {
        DummyScores.DUMMY_SCORE_ARTIFACT: DummyScoreArtifact,
        DummyScores.NO_HYPERPARAMS_ARTIFACT: NoHyperparamsArtifact,
        CustomScores.CUSTOM_SCORE_ARTIFACT: CustomScoreArtifact,
    }


@pytest.mark.parametrize(
    "artifact_type, scale, artifact_configurations, expected_artifact_class, expected_hyperparams",
    [
        (
            DummyScores.DUMMY_SCORE_ARTIFACT,
            1.0,
            {"DUMMY_SCORE_ARTIFACT": {"adjust_scale": True}},
            DummyScoreArtifact,
            DummyScoreHyperparams(adjust_scale=True),
        ),
        (
            DummyScores.DUMMY_SCORE_ARTIFACT,
            10.0,
            {
                "DUMMY_SCORE_ARTIFACT": {"adjust_scale": False},
                "CUSTOM_SCORE_ARTIFACT": {"result": 1.0},
            },
            DummyScoreArtifact,
            DummyScoreHyperparams(adjust_scale=False),
        ),
        (
            CustomScores.CUSTOM_SCORE_ARTIFACT,
            5.0,
            {"CUSTOM_SCORE_ARTIFACT": {"result": 42.0}},
            CustomScoreArtifact,
            CustomScoreHyperparams(result=42.0),
        ),
        (
            DummyScores.NO_HYPERPARAMS_ARTIFACT,
            1.0,
            {},
            NoHyperparamsArtifact,
            NO_ARTIFACT_HYPERPARAMS,
        ),
        (
            DummyScores.NO_HYPERPARAMS_ARTIFACT,
            2.0,
            {"NO_HYPERPARAMS_ARTIFACT": {"ignored": 1}},
            NoHyperparamsArtifact,
            NO_ARTIFACT_HYPERPARAMS,
        ),
    ],
)
def test_get(
    artifact_repository: Repository,
    artifact_type: DummyScoreType[Any],
    scale: float,
    artifact_configurations: Mapping[str, Mapping[str, Any]],
    expected_artifact_class: type[Artifact[Any, Any, Any, Any]],
    expected_hyperparams: ArtifactHyperparams,
) -> None:
    artifact = ArtifactRepositoryReader.get(
        artifact_type=artifact_type,
        resource_spec=DummyResourceSpec(scale=scale),
        artifact_repository=artifact_repository,
        artifact_configurations=artifact_configurations,
    )
    assert type(artifact) is expected_artifact_class
    assert artifact.resource_spec == DummyResourceSpec(scale=scale)
    assert artifact.hyperparams == expected_hyperparams


@pytest.mark.parametrize(
    "artifact_type, hyperparams, artifact_configurations",
    [
        (
            DummyScores.DUMMY_SCORE_ARTIFACT,
            DummyScoreHyperparams(adjust_scale=False),
            {"DUMMY_SCORE_ARTIFACT": {"adjust_scale": True}},
        ),
        (
            DummyScores.DUMMY_SCORE_ARTIFACT,
            ExtendedDummyScoreHyperparams(adjust_scale=False, comment="subclass"),
            {},
        ),
        (
            CustomScores.CUSTOM_SCORE_ARTIFACT,
            CustomScoreHyperparams(result=42.0),
            {"CUSTOM_SCORE_ARTIFACT": {"wrong_field": 0}},
        ),
        (DummyScores.NO_HYPERPARAMS_ARTIFACT, NO_ARTIFACT_HYPERPARAMS, {}),
    ],
)
def test_get_with_hyperparams(
    artifact_repository: Repository,
    artifact_type: DummyScoreType[Any],
    hyperparams: ArtifactHyperparams,
    artifact_configurations: Mapping[str, Mapping[str, Any]],
) -> None:
    artifact = ArtifactRepositoryReader.get(
        artifact_type=artifact_type,
        resource_spec=DummyResourceSpec(scale=1.0),
        artifact_repository=artifact_repository,
        artifact_configurations=artifact_configurations,
        hyperparams=hyperparams,
    )
    assert type(artifact) is artifact_repository[artifact_type]
    assert artifact.hyperparams is hyperparams


@pytest.mark.parametrize(
    "artifact_type, hyperparams, expected_class, received_class",
    [
        (
            DummyScores.DUMMY_SCORE_ARTIFACT,
            CustomScoreHyperparams(result=0.0),
            DummyScoreHyperparams,
            CustomScoreHyperparams,
        ),
        (
            DummyScores.DUMMY_SCORE_ARTIFACT,
            NO_ARTIFACT_HYPERPARAMS,
            DummyScoreHyperparams,
            NoArtifactHyperparams,
        ),
        (
            DummyScores.NO_HYPERPARAMS_ARTIFACT,
            DummyScoreHyperparams(adjust_scale=True),
            NoArtifactHyperparams,
            DummyScoreHyperparams,
        ),
        (DummyScores.DUMMY_SCORE_ARTIFACT, {"adjust_scale": True}, DummyScoreHyperparams, dict),
    ],
)
def test_get_with_hyperparams_of_another_artifact(
    artifact_repository: Repository,
    artifact_type: DummyScoreType[Any],
    hyperparams: Any,  # of another class than the artifact type names
    expected_class: type[Any],
    received_class: type[Any],
) -> None:
    expected_error_message = (
        f"Artifact {artifact_type.name} takes hyperparams of type "
        f"{expected_class.__module__}.{expected_class.__qualname__}, "
        f"got {received_class.__module__}.{received_class.__qualname__}"
    )
    with pytest.raises(TypeError, match=f"^{re.escape(expected_error_message)}$"):
        ArtifactRepositoryReader.get(
            artifact_type=artifact_type,
            resource_spec=DummyResourceSpec(scale=1.0),
            artifact_repository=artifact_repository,
            artifact_configurations={"DUMMY_SCORE_ARTIFACT": {"adjust_scale": True}},
            hyperparams=hyperparams,
        )


@pytest.mark.parametrize(
    "artifact_type", [DummyScores.NOT_REGISTERED, NamesakeScores.DUMMY_SCORE_ARTIFACT]
)
def test_get_unregistered_artifact(
    artifact_repository: Repository,
    artifact_type: DummyScoreType[Any],
) -> None:
    with pytest.raises(ValueError, match=f"^Artifact {artifact_type.name} not registered$"):
        ArtifactRepositoryReader.get(
            artifact_type=artifact_type,
            resource_spec=DummyResourceSpec(scale=1.0),
            artifact_repository=artifact_repository,
            artifact_configurations={"DUMMY_SCORE_ARTIFACT": {"adjust_scale": True}},
        )


@pytest.mark.parametrize(
    "artifact_configurations, expected_error_message",
    [
        ({}, "Missing config for hyperparams type DummyScoreHyperparams"),
        (
            {"CUSTOM_SCORE_ARTIFACT": {"adjust_scale": True}},
            "Missing config for hyperparams type DummyScoreHyperparams",
        ),
        (
            {"DUMMY_SCORE_ARTIFACT": {}},
            "Error instantiating 'DummyScoreHyperparams' with arguments {}",
        ),
        (
            {"DUMMY_SCORE_ARTIFACT": {"wrong_field": 0}},
            "Error instantiating 'DummyScoreHyperparams' with arguments {'wrong_field': 0}",
        ),
        (
            {"DUMMY_SCORE_ARTIFACT": {"adjust_scale": True, "extra": 0}},
            "Error instantiating 'DummyScoreHyperparams' "
            "with arguments {'adjust_scale': True, 'extra': 0}",
        ),
    ],
)
def test_get_with_invalid_config(
    artifact_repository: Repository,
    artifact_configurations: Mapping[str, Mapping[str, Any]],
    expected_error_message: str,
) -> None:
    with pytest.raises(ValueError, match=f"^{re.escape(expected_error_message)}"):
        ArtifactRepositoryReader.get(
            artifact_type=DummyScores.DUMMY_SCORE_ARTIFACT,
            resource_spec=DummyResourceSpec(scale=1.0),
            artifact_repository=artifact_repository,
            artifact_configurations=artifact_configurations,
        )


def test_get_artifact_type_in_no_catalog() -> None:
    artifact_type = DummyScoreType(hyperparams_class=NoArtifactHyperparams)
    with pytest.raises(ValueError, match="^Artifact type in no catalog: DummyScoreType"):
        ArtifactRepositoryReader.get(
            artifact_type=artifact_type,
            resource_spec=DummyResourceSpec(scale=1.0),
            artifact_repository={artifact_type: NoHyperparamsArtifact},
            artifact_configurations={},
            hyperparams=NO_ARTIFACT_HYPERPARAMS,
        )
