import warnings
from typing import Any

import pytest
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.orchestration.registration import ArtifactRegistration
from artifact_core._base.orchestration.repository import ArtifactRepository
from artifact_core._base.primitives.artifact_type import ArtifactCatalog
from artifact_core._base.typing.artifact_result import Score

from tests._support.base.artifacts.scores.no_hyperparams import NoHyperparamsArtifact
from tests._support.base.artifacts.scores.unregistered import UnregisteredArtifact
from tests._support.base.resource_spec import DummyResourceSpec
from tests._support.base.resources import DummyArtifactResources
from tests._support.base.types.scores import DummyScores, DummyScoreType

Repository = ArtifactRepository[DummyArtifactResources, Score, DummyResourceSpec]


class NamesakeScores(ArtifactCatalog):
    NOT_REGISTERED = DummyScoreType(hyperparams_class=NoArtifactHyperparams)


def test_register_artifacts() -> None:
    repository: Repository = {}
    for artifact_type, artifact_class in [
        (DummyScores.NO_HYPERPARAMS_ARTIFACT, NoHyperparamsArtifact),
        (DummyScores.NOT_REGISTERED, UnregisteredArtifact),
    ]:
        registration = ArtifactRegistration(artifact_type=artifact_type, repository=repository)
        assert registration(artifact_class) is artifact_class
    assert repository == {
        DummyScores.NO_HYPERPARAMS_ARTIFACT: NoHyperparamsArtifact,
        DummyScores.NOT_REGISTERED: UnregisteredArtifact,
    }


def test_register_another_class_for_an_artifact_type() -> None:
    repository: Repository = {DummyScores.NOT_REGISTERED: NoHyperparamsArtifact}
    registration = ArtifactRegistration(
        artifact_type=DummyScores.NOT_REGISTERED, repository=repository
    )
    with pytest.warns(
        UserWarning, match="^Artifact already registered for DummyScores.NOT_REGISTERED$"
    ) as caught_warnings:
        assert registration(UnregisteredArtifact) is UnregisteredArtifact
    assert caught_warnings[0].filename == __file__
    assert repository == {DummyScores.NOT_REGISTERED: NoHyperparamsArtifact}


def test_register_the_same_class_again() -> None:
    repository: Repository = {DummyScores.NOT_REGISTERED: UnregisteredArtifact}
    registration = ArtifactRegistration(
        artifact_type=DummyScores.NOT_REGISTERED, repository=repository
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert registration(UnregisteredArtifact) is UnregisteredArtifact
    assert repository == {DummyScores.NOT_REGISTERED: UnregisteredArtifact}


def test_register_an_artifact_type_with_the_name_of_another() -> None:
    repository: Repository = {DummyScores.NOT_REGISTERED: UnregisteredArtifact}
    registration = ArtifactRegistration(
        artifact_type=NamesakeScores.NOT_REGISTERED, repository=repository
    )
    expected_message = (
        "^Two artifact types are named NOT_REGISTERED: "
        f"{DummyScores.__module__}.DummyScores.NOT_REGISTERED and "
        f"{__name__}.NamesakeScores.NOT_REGISTERED$"
    )
    with pytest.warns(UserWarning, match=expected_message) as caught_warnings:
        registration(NoHyperparamsArtifact)
    assert caught_warnings[0].filename == __file__
    assert repository == {
        DummyScores.NOT_REGISTERED: UnregisteredArtifact,
        NamesakeScores.NOT_REGISTERED: NoHyperparamsArtifact,
    }


def test_register_something_other_than_a_class() -> None:
    def build(*args: Any) -> UnregisteredArtifact:
        return UnregisteredArtifact(*args)

    repository: Repository = {}
    registration = ArtifactRegistration(
        artifact_type=DummyScores.NOT_REGISTERED, repository=repository
    )
    with pytest.raises(TypeError, match="^Expected an artifact class, got <function"):
        registration(build)
    assert repository == {}


def test_register_an_artifact_type_in_no_catalog() -> None:
    registration = ArtifactRegistration(
        artifact_type=DummyScoreType(hyperparams_class=NoArtifactHyperparams),
        repository={DummyScores.NOT_REGISTERED: UnregisteredArtifact},
    )
    with pytest.raises(ValueError, match="^Artifact type in no catalog: DummyScoreType"):
        registration(UnregisteredArtifact)
