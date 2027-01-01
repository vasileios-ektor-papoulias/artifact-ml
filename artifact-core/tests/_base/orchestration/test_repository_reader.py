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
from artifact_core._base.orchestration.repository import (
    ArtifactHyperparamsRepository,
    ArtifactRepository,
)
from artifact_core._base.orchestration.repository_reader import ArtifactRepositoryReader
from artifact_core._base.typing.artifact_result import Score

from tests._base.dummy.artifacts.scores.custom import CustomScoreArtifact, CustomScoreHyperparams
from tests._base.dummy.artifacts.scores.dummy import DummyScoreArtifact, DummyScoreHyperparams
from tests._base.dummy.artifacts.scores.no_hyperparams import NoHyperparamsArtifact
from tests._base.dummy.resource_spec import DummyResourceSpec
from tests._base.dummy.resources import DummyArtifactResources
from tests._base.dummy.types.scores import DummyScoreType


@dataclass(frozen=True)
class ExtendedDummyScoreHyperparams(DummyScoreHyperparams):
    comment: str


@pytest.mark.unit
@pytest.mark.parametrize(
    "artifact_type, resource_spec, artifact_repository, hyperparams_repository, "
    + "artifact_configurations, expected_artifact_class, expected_hyperparams",
    [
        (
            DummyScoreType.DUMMY_SCORE_ARTIFACT,
            DummyResourceSpec(scale=1.0),
            {"DUMMY_SCORE_ARTIFACT": DummyScoreArtifact},
            {"DUMMY_SCORE_ARTIFACT": DummyScoreHyperparams},
            {"DUMMY_SCORE_ARTIFACT": {"adjust_scale": True}},
            DummyScoreArtifact,
            DummyScoreHyperparams(adjust_scale=True),
        ),
        (
            DummyScoreType.DUMMY_SCORE_ARTIFACT,
            DummyResourceSpec(scale=10.0),
            {"DUMMY_SCORE_ARTIFACT": DummyScoreArtifact},
            {"DUMMY_SCORE_ARTIFACT": DummyScoreHyperparams},
            {"DUMMY_SCORE_ARTIFACT": {"adjust_scale": False}},
            DummyScoreArtifact,
            DummyScoreHyperparams(adjust_scale=False),
        ),
        (
            DummyScoreType.NO_HYPERPARAMS_ARTIFACT,
            DummyResourceSpec(scale=1.0),
            {"NO_HYPERPARAMS_ARTIFACT": NoHyperparamsArtifact},
            {},
            {},
            NoHyperparamsArtifact,
            NO_ARTIFACT_HYPERPARAMS,
        ),
        (
            DummyScoreType.NO_HYPERPARAMS_ARTIFACT,
            DummyResourceSpec(scale=2.0),
            {"NO_HYPERPARAMS_ARTIFACT": NoHyperparamsArtifact},
            {"NO_HYPERPARAMS_ARTIFACT": NoArtifactHyperparams},
            {},
            NoHyperparamsArtifact,
            NO_ARTIFACT_HYPERPARAMS,
        ),
        (
            "CUSTOM_SCORE_ARTIFACT",
            DummyResourceSpec(scale=1.0),
            {"CUSTOM_SCORE_ARTIFACT": CustomScoreArtifact},
            {"CUSTOM_SCORE_ARTIFACT": CustomScoreHyperparams},
            {"CUSTOM_SCORE_ARTIFACT": {"result": 42.0}},
            CustomScoreArtifact,
            CustomScoreHyperparams(result=42.0),
        ),
        (
            "CUSTOM_SCORE_ARTIFACT",
            DummyResourceSpec(scale=5.0),
            {"CUSTOM_SCORE_ARTIFACT": CustomScoreArtifact},
            {"CUSTOM_SCORE_ARTIFACT": CustomScoreHyperparams},
            {"CUSTOM_SCORE_ARTIFACT": {"result": 0.0}},
            CustomScoreArtifact,
            CustomScoreHyperparams(result=0.0),
        ),
        (
            DummyScoreType.DUMMY_SCORE_ARTIFACT,
            DummyResourceSpec(scale=3.0),
            {
                "DUMMY_SCORE_ARTIFACT": DummyScoreArtifact,
                "OTHER_ARTIFACT": CustomScoreArtifact,
            },
            {
                "DUMMY_SCORE_ARTIFACT": DummyScoreHyperparams,
                "OTHER_ARTIFACT": CustomScoreHyperparams,
            },
            {
                "DUMMY_SCORE_ARTIFACT": {"adjust_scale": True},
                "OTHER_ARTIFACT": {"result": 1.0},
            },
            DummyScoreArtifact,
            DummyScoreHyperparams(adjust_scale=True),
        ),
    ],
)
def test_get(
    artifact_type: DummyScoreType | str,
    resource_spec: DummyResourceSpec,
    artifact_repository: ArtifactRepository[DummyArtifactResources, DummyResourceSpec, Score],
    hyperparams_repository: ArtifactHyperparamsRepository,
    artifact_configurations: Mapping[str, Mapping[str, Any]],
    expected_artifact_class: type[Artifact[Any, Any, Any, Any]],
    expected_hyperparams: ArtifactHyperparams | NoArtifactHyperparams,
):
    artifact: Artifact[Any, Any, Any, Any] = ArtifactRepositoryReader.get(
        artifact_type=artifact_type,
        resource_spec=resource_spec,
        artifact_repository=artifact_repository,
        artifact_hyperparams_repository=hyperparams_repository,
        artifact_configurations=artifact_configurations,
    )

    assert isinstance(artifact, expected_artifact_class)
    assert artifact.resource_spec == resource_spec
    assert artifact.hyperparams == expected_hyperparams


@pytest.mark.unit
@pytest.mark.parametrize(
    "artifact_type, artifact_class, hyperparams_class, artifact_config, hyperparams",
    [
        (
            DummyScoreType.DUMMY_SCORE_ARTIFACT,
            DummyScoreArtifact,
            DummyScoreHyperparams,
            {"adjust_scale": True},
            DummyScoreHyperparams(adjust_scale=False),
        ),
        (
            DummyScoreType.DUMMY_SCORE_ARTIFACT,
            DummyScoreArtifact,
            DummyScoreHyperparams,
            {"adjust_scale": True},
            ExtendedDummyScoreHyperparams(adjust_scale=False, comment="subclass"),
        ),
        (
            "CUSTOM_SCORE_ARTIFACT",
            CustomScoreArtifact,
            CustomScoreHyperparams,
            {"wrong_field": 0},
            CustomScoreHyperparams(result=42.0),
        ),
        (
            DummyScoreType.NO_HYPERPARAMS_ARTIFACT,
            NoHyperparamsArtifact,
            NoArtifactHyperparams,
            {},
            NO_ARTIFACT_HYPERPARAMS,
        ),
    ],
)
def test_get_with_hyperparams_instance(
    artifact_type: DummyScoreType | str,
    artifact_class: type[Artifact[Any, Any, Any, Any]],
    hyperparams_class: type[ArtifactHyperparams],
    artifact_config: Mapping[str, Any],
    hyperparams: ArtifactHyperparams,
):
    name = artifact_type if isinstance(artifact_type, str) else artifact_type.name
    artifact: Artifact[Any, Any, Any, Any] = ArtifactRepositoryReader.get(
        artifact_type=artifact_type,
        resource_spec=DummyResourceSpec(scale=1.0),
        artifact_repository={name: artifact_class},
        artifact_hyperparams_repository={name: hyperparams_class},
        artifact_configurations={name: artifact_config},
        hyperparams=hyperparams,
    )
    assert isinstance(artifact, artifact_class)
    assert artifact.hyperparams is hyperparams


@pytest.mark.unit
@pytest.mark.parametrize("artifact_configurations", [{}, {"CUSTOM_SCORE_ARTIFACT": {"result": 1}}])
def test_get_with_hyperparams_mapping(artifact_configurations: Mapping[str, Mapping[str, Any]]):
    artifact: Artifact[Any, Any, Any, Any] = ArtifactRepositoryReader.get(
        artifact_type="CUSTOM_SCORE_ARTIFACT",
        resource_spec=DummyResourceSpec(scale=1.0),
        artifact_repository={"CUSTOM_SCORE_ARTIFACT": CustomScoreArtifact},
        artifact_hyperparams_repository={"CUSTOM_SCORE_ARTIFACT": CustomScoreHyperparams},
        artifact_configurations=artifact_configurations,
        hyperparams={"result": 42.0},
    )
    assert artifact.hyperparams == CustomScoreHyperparams(result=42.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    "hyperparams_repository, hyperparams, expected_class, received_class",
    [
        (
            {"DUMMY_SCORE_ARTIFACT": DummyScoreHyperparams},
            CustomScoreHyperparams(result=0.0),
            "tests._base.dummy.artifacts.scores.dummy.DummyScoreHyperparams",
            "tests._base.dummy.artifacts.scores.custom.CustomScoreHyperparams",
        ),
        (
            {"DUMMY_SCORE_ARTIFACT": DummyScoreHyperparams},
            NO_ARTIFACT_HYPERPARAMS,
            "tests._base.dummy.artifacts.scores.dummy.DummyScoreHyperparams",
            "artifact_core._base.core.hyperparams.NoArtifactHyperparams",
        ),
        (
            {},
            DummyScoreHyperparams(adjust_scale=True),
            "artifact_core._base.core.hyperparams.NoArtifactHyperparams",
            "tests._base.dummy.artifacts.scores.dummy.DummyScoreHyperparams",
        ),
    ],
)
def test_get_with_hyperparams_of_another_artifact(
    hyperparams_repository: ArtifactHyperparamsRepository,
    hyperparams: ArtifactHyperparams,
    expected_class: str,
    received_class: str,
):
    expected_error_message = (
        f"Artifact DUMMY_SCORE_ARTIFACT takes hyperparams of type {expected_class}, "
        f"got {received_class}"
    )
    with pytest.raises(TypeError, match=f"^{re.escape(expected_error_message)}$"):
        ArtifactRepositoryReader.get(
            artifact_type=DummyScoreType.DUMMY_SCORE_ARTIFACT,
            resource_spec=DummyResourceSpec(scale=1.0),
            artifact_repository={"DUMMY_SCORE_ARTIFACT": DummyScoreArtifact},
            artifact_hyperparams_repository=hyperparams_repository,
            artifact_configurations={"DUMMY_SCORE_ARTIFACT": {"adjust_scale": True}},
            hyperparams=hyperparams,
        )


@pytest.mark.unit
@pytest.mark.parametrize("hyperparams", [{}, {"wrong_field": 0}, {"result": 1.0, "extra": 0}])
def test_get_with_invalid_hyperparams_mapping(hyperparams: Mapping[str, Any]):
    with pytest.raises(ValueError, match="Error instantiating 'CustomScoreHyperparams'") as error:
        ArtifactRepositoryReader.get(
            artifact_type="CUSTOM_SCORE_ARTIFACT",
            resource_spec=DummyResourceSpec(scale=1.0),
            artifact_repository={"CUSTOM_SCORE_ARTIFACT": CustomScoreArtifact},
            artifact_hyperparams_repository={"CUSTOM_SCORE_ARTIFACT": CustomScoreHyperparams},
            artifact_configurations={"CUSTOM_SCORE_ARTIFACT": {"result": 1.0}},
            hyperparams=hyperparams,
        )
    assert str(hyperparams) in str(error.value)


@pytest.mark.unit
@pytest.mark.parametrize(
    "hyperparams_repository", [{}, {"NO_HYPERPARAMS_ARTIFACT": NoArtifactHyperparams}]
)
@pytest.mark.parametrize("hyperparams", [{}, {"trim": 0.1}])
def test_get_with_hyperparams_mapping_for_artifact_without_hyperparams(
    hyperparams_repository: ArtifactHyperparamsRepository, hyperparams: Mapping[str, Any]
):
    expected_error_message = (
        f"Artifact NO_HYPERPARAMS_ARTIFACT takes no hyperparams, got {hyperparams}"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(expected_error_message)}$"):
        ArtifactRepositoryReader.get(
            artifact_type="NO_HYPERPARAMS_ARTIFACT",
            resource_spec=DummyResourceSpec(scale=1.0),
            artifact_repository={"NO_HYPERPARAMS_ARTIFACT": NoHyperparamsArtifact},
            artifact_hyperparams_repository=hyperparams_repository,
            artifact_configurations={},
            hyperparams=hyperparams,
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "artifact_type, expected_error_message",
    [
        (DummyScoreType.NOT_REGISTERED, "Artifact NOT_REGISTERED not registered"),
        ("UNREGISTERED_ARTIFACT", "Artifact UNREGISTERED_ARTIFACT not registered"),
        ("", "Artifact  not registered"),
    ],
)
def test_get_unregistered_artifact(
    artifact_type: DummyScoreType | str,
    expected_error_message: str,
):
    resource_spec = DummyResourceSpec(scale=1.0)
    artifact_repository: ArtifactRepository[DummyArtifactResources, DummyResourceSpec, Score] = {}
    hyperparams_repository: ArtifactHyperparamsRepository = {}
    artifact_configurations: dict[str, dict[str, Any]] = {}

    with pytest.raises(ValueError, match=expected_error_message):
        ArtifactRepositoryReader.get(
            artifact_type=artifact_type,
            resource_spec=resource_spec,
            artifact_repository=artifact_repository,
            artifact_hyperparams_repository=hyperparams_repository,
            artifact_configurations=artifact_configurations,
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "artifact_type, hyperparams_class",
    [
        (DummyScoreType.DUMMY_SCORE_ARTIFACT, DummyScoreHyperparams),
        ("CUSTOM_SCORE_ARTIFACT", CustomScoreHyperparams),
    ],
)
def test_get_missing_config(
    artifact_type: DummyScoreType | str,
    hyperparams_class: type[ArtifactHyperparams],
):
    key = artifact_type if isinstance(artifact_type, str) else artifact_type.name
    resource_spec = DummyResourceSpec(scale=1.0)
    artifact_repository: ArtifactRepository[DummyArtifactResources, DummyResourceSpec, Score] = {
        key: DummyScoreArtifact
    }
    hyperparams_repository: ArtifactHyperparamsRepository = {key: hyperparams_class}
    artifact_configurations: dict[str, dict[str, Any]] = {}

    with pytest.raises(
        ValueError,
        match=f"Missing config for hyperparams type {hyperparams_class.__name__}",
    ):
        ArtifactRepositoryReader.get(
            artifact_type=artifact_type,
            resource_spec=resource_spec,
            artifact_repository=artifact_repository,
            artifact_hyperparams_repository=hyperparams_repository,
            artifact_configurations=artifact_configurations,
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "artifact_type, hyperparams_class, invalid_config",
    [
        (DummyScoreType.DUMMY_SCORE_ARTIFACT, DummyScoreHyperparams, {}),
        (DummyScoreType.DUMMY_SCORE_ARTIFACT, DummyScoreHyperparams, {"invalid_param": True}),
        ("CUSTOM_SCORE_ARTIFACT", CustomScoreHyperparams, {}),
        ("CUSTOM_SCORE_ARTIFACT", CustomScoreHyperparams, {"wrong_field": 0}),
    ],
)
def test_get_invalid_config(
    artifact_type: DummyScoreType | str,
    hyperparams_class: type[ArtifactHyperparams],
    invalid_config: dict[str, Any],
):
    key = artifact_type if isinstance(artifact_type, str) else artifact_type.name
    resource_spec = DummyResourceSpec(scale=1.0)
    artifact_repository: ArtifactRepository[DummyArtifactResources, DummyResourceSpec, Score] = {
        key: DummyScoreArtifact
    }
    hyperparams_repository: ArtifactHyperparamsRepository = {key: hyperparams_class}
    artifact_configurations = {key: invalid_config}

    with pytest.raises(
        ValueError,
        match=f"Error instantiating '{hyperparams_class.__name__}'",
    ):
        ArtifactRepositoryReader.get(
            artifact_type=artifact_type,
            resource_spec=resource_spec,
            artifact_repository=artifact_repository,
            artifact_hyperparams_repository=hyperparams_repository,
            artifact_configurations=artifact_configurations,
        )
