import copy
import pickle
from typing import Any

import pytest
from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog

from tests._support.base.artifacts.scores.custom import CustomScores
from tests._support.base.hyperparams.scores import CustomScoreHyperparams, DummyScoreHyperparams
from tests._support.base.types.scores import DummyScores, DummyScoreType


class ExtendedScores(DummyScores):
    EXTRA_SCORE = DummyScoreType(hyperparams_class=CustomScoreHyperparams)


@pytest.mark.parametrize(
    "artifact_type, expected_name, expected_catalog, expected_hyperparams_class",
    [
        (
            DummyScores.DUMMY_SCORE_ARTIFACT,
            "DUMMY_SCORE_ARTIFACT",
            DummyScores,
            DummyScoreHyperparams,
        ),
        (
            DummyScores.NO_HYPERPARAMS_ARTIFACT,
            "NO_HYPERPARAMS_ARTIFACT",
            DummyScores,
            NoArtifactHyperparams,
        ),
        (
            CustomScores.CUSTOM_SCORE_ARTIFACT,
            "CUSTOM_SCORE_ARTIFACT",
            CustomScores,
            CustomScoreHyperparams,
        ),
        (
            ExtendedScores.DUMMY_SCORE_ARTIFACT,
            "DUMMY_SCORE_ARTIFACT",
            DummyScores,
            DummyScoreHyperparams,
        ),
    ],
)
def test_properties(
    artifact_type: DummyScoreType[Any],
    expected_name: str,
    expected_catalog: type[ArtifactCatalog],
    expected_hyperparams_class: type[ArtifactHyperparams],
) -> None:
    assert artifact_type.name == expected_name
    assert artifact_type.catalog is expected_catalog
    assert artifact_type.hyperparams_class is expected_hyperparams_class
    assert repr(artifact_type) == f"{expected_catalog.__name__}.{expected_name}"


def test_artifact_type_in_no_catalog() -> None:
    artifact_type = DummyScoreType(hyperparams_class=DummyScoreHyperparams)
    assert repr(artifact_type) == "DummyScoreType(hyperparams_class=DummyScoreHyperparams)"
    expected_error_message = (
        r"^Artifact type in no catalog: "
        r"DummyScoreType\(hyperparams_class=DummyScoreHyperparams\)$"
    )
    with pytest.raises(ValueError, match=expected_error_message):
        _ = artifact_type.name
    with pytest.raises(ValueError, match=expected_error_message):
        _ = artifact_type.catalog


def test_attribute_of_another_class_names_no_artifact_type() -> None:
    artifact_type = DummyScoreType(hyperparams_class=NoArtifactHyperparams)

    class Plan:
        FAVOURITE = artifact_type

    class Scores(ArtifactCatalog):
        MY_SCORE = artifact_type

    assert Plan.FAVOURITE is Scores.MY_SCORE
    assert artifact_type.name == "MY_SCORE"
    assert artifact_type.catalog is Scores


def test_artifact_types_with_the_same_hyperparams_class_are_distinct() -> None:
    assert DummyScores.NO_HYPERPARAMS_ARTIFACT != DummyScores.NOT_REGISTERED
    assert len(set(DummyScores.get_artifact_types())) == len(DummyScores.get_artifact_types())


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
@pytest.mark.parametrize("artifact_type", ExtendedScores.get_artifact_types())
def test_pickle(artifact_type: DummyScoreType[Any], protocol: int) -> None:
    pickled = pickle.dumps(artifact_type, protocol=protocol)
    assert pickle.loads(pickled) is artifact_type


@pytest.mark.parametrize("artifact_type", ExtendedScores.get_artifact_types())
def test_copy(artifact_type: DummyScoreType[Any]) -> None:
    assert copy.copy(artifact_type) is artifact_type
    assert copy.deepcopy(artifact_type) is artifact_type


def test_get_artifact_types() -> None:
    assert ArtifactCatalog.get_artifact_types() == []
    assert DummyScores.get_artifact_types() == [
        DummyScores.DUMMY_SCORE_ARTIFACT,
        DummyScores.NO_HYPERPARAMS_ARTIFACT,
        DummyScores.IN_ALTERNATIVE_REGISTRY,
        DummyScores.NOT_REGISTERED,
    ]
    assert ExtendedScores.get_artifact_types() == [
        *DummyScores.get_artifact_types(),
        ExtendedScores.EXTRA_SCORE,
    ]


def test_name_taken_by_an_inherited_artifact_type() -> None:
    with pytest.raises(
        ValueError,
        match=(
            "^Artifact type name NOT_REGISTERED in catalog Scores "
            "is taken by DummyScores.NOT_REGISTERED$"
        ),
    ):

        class Scores(DummyScores):  # pyright: ignore[reportUnusedClass]
            NOT_REGISTERED = DummyScoreType(hyperparams_class=NoArtifactHyperparams)


def test_name_taken_in_another_inherited_catalog() -> None:
    class OtherScores(ArtifactCatalog):
        NOT_REGISTERED = DummyScoreType(hyperparams_class=NoArtifactHyperparams)

    with pytest.raises(ValueError, match="^Artifact type name NOT_REGISTERED in catalog Scores"):

        class Scores(OtherScores, DummyScores): ...  # pyright: ignore[reportUnusedClass]


def test_artifact_type_in_two_catalogs() -> None:
    with pytest.raises(
        ValueError,
        match=(
            "^Artifact type Scores.MY_SCORE is already defined as DummyScores.DUMMY_SCORE_ARTIFACT$"
        ),
    ):

        class Scores(ArtifactCatalog):  # pyright: ignore[reportUnusedClass]
            MY_SCORE = DummyScores.DUMMY_SCORE_ARTIFACT


def test_artifact_type_with_two_names() -> None:
    with pytest.raises(
        ValueError, match="^Artifact type Scores.SECOND is already defined as Scores.FIRST$"
    ):

        class Scores(ArtifactCatalog):  # pyright: ignore[reportUnusedClass]
            FIRST = DummyScoreType(hyperparams_class=NoArtifactHyperparams)
            SECOND = FIRST
