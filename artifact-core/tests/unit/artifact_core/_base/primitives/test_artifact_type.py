import copy
import pickle

import pytest
from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams

from tests._support.base.hyperparams.keyed_scores import (
    OffsetScoreHyperparams,
    PowerScoreHyperparams,
)
from tests._support.base.types.keyed_scores import DummyKeyedScoreType


@pytest.mark.parametrize("artifact_type", list(DummyKeyedScoreType))
def test_member(artifact_type: DummyKeyedScoreType) -> None:
    assert artifact_type.member is artifact_type


@pytest.mark.parametrize(
    "artifact_type, expected_hyperparams_class",
    [
        (DummyKeyedScoreType.OFFSET_SCORE, OffsetScoreHyperparams),
        (DummyKeyedScoreType.POWER_SCORE, PowerScoreHyperparams),
        (DummyKeyedScoreType.IDENTITY_SCORE, NoArtifactHyperparams),
        (DummyKeyedScoreType.NEGATED_SCORE, NoArtifactHyperparams),
    ],
)
def test_artifact_key(
    artifact_type: DummyKeyedScoreType, expected_hyperparams_class: type[ArtifactHyperparams]
) -> None:
    assert artifact_type.has_artifact_key
    assert artifact_type.artifact_key is artifact_type.value
    assert artifact_type.artifact_key.hyperparams_class is expected_hyperparams_class


def test_artifact_key_of_string_valued_member() -> None:
    artifact_type = DummyKeyedScoreType.STRING_VALUED_SCORE
    assert not artifact_type.has_artifact_key
    with pytest.raises(ValueError, match="Artifact type STRING_VALUED_SCORE has no artifact key"):
        _ = artifact_type.artifact_key


def test_members_with_the_same_hyperparams_class_are_distinct() -> None:
    assert [artifact_type.name for artifact_type in DummyKeyedScoreType] == [
        "OFFSET_SCORE",
        "POWER_SCORE",
        "IDENTITY_SCORE",
        "NEGATED_SCORE",
        "STRING_VALUED_SCORE",
    ]


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
@pytest.mark.parametrize("artifact_type", list(DummyKeyedScoreType))
def test_pickle(artifact_type: DummyKeyedScoreType, protocol: int) -> None:
    pickled = pickle.dumps(artifact_type, protocol=protocol)
    assert pickle.loads(pickled) is artifact_type


@pytest.mark.parametrize("artifact_type", list(DummyKeyedScoreType))
def test_copy(artifact_type: DummyKeyedScoreType) -> None:
    assert copy.copy(artifact_type) is artifact_type
    assert copy.deepcopy(artifact_type) is artifact_type
