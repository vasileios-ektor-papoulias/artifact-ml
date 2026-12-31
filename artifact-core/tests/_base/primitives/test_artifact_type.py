import copy
import pickle
from typing import Type

import pytest
from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams

from tests._base.dummy.hyperparams.keyed_scores import (
    OffsetScoreHyperparams,
    PowerScoreHyperparams,
)
from tests._base.dummy.types.keyed_scores import DummyKeyedScoreType


@pytest.mark.unit
@pytest.mark.parametrize("artifact_type", list(DummyKeyedScoreType))
def test_member(artifact_type: DummyKeyedScoreType):
    assert artifact_type.member is artifact_type


@pytest.mark.unit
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
    artifact_type: DummyKeyedScoreType, expected_hyperparams_class: Type[ArtifactHyperparams]
):
    assert artifact_type.has_artifact_key
    assert artifact_type.artifact_key is artifact_type.value
    assert artifact_type.artifact_key.hyperparams_class is expected_hyperparams_class


@pytest.mark.unit
def test_artifact_key_of_string_valued_member():
    artifact_type = DummyKeyedScoreType.STRING_VALUED_SCORE
    assert not artifact_type.has_artifact_key
    with pytest.raises(ValueError, match="Artifact type STRING_VALUED_SCORE has no artifact key"):
        _ = artifact_type.artifact_key


@pytest.mark.unit
def test_members_with_the_same_hyperparams_class_are_distinct():
    assert [artifact_type.name for artifact_type in DummyKeyedScoreType] == [
        "OFFSET_SCORE",
        "POWER_SCORE",
        "IDENTITY_SCORE",
        "NEGATED_SCORE",
        "STRING_VALUED_SCORE",
    ]


@pytest.mark.unit
@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
@pytest.mark.parametrize("artifact_type", list(DummyKeyedScoreType))
def test_pickle(artifact_type: DummyKeyedScoreType, protocol: int):
    pickled = pickle.dumps(artifact_type, protocol=protocol)
    assert pickle.loads(pickled) is artifact_type


@pytest.mark.unit
@pytest.mark.parametrize("artifact_type", list(DummyKeyedScoreType))
def test_copy(artifact_type: DummyKeyedScoreType):
    assert copy.copy(artifact_type) is artifact_type
    assert copy.deepcopy(artifact_type) is artifact_type
