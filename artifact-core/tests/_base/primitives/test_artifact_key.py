from typing import Type

import pytest
from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_key import ArtifactKey

from tests._base.dummy.hyperparams.keyed_scores import OffsetScoreHyperparams


@pytest.mark.unit
@pytest.mark.parametrize("hyperparams_class", [OffsetScoreHyperparams, NoArtifactHyperparams])
def test_hyperparams_class(hyperparams_class: Type[ArtifactHyperparams]):
    key = ArtifactKey(hyperparams_class=hyperparams_class)
    assert key.hyperparams_class is hyperparams_class


@pytest.mark.unit
def test_keys_with_the_same_hyperparams_class_are_distinct():
    first = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    second = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    assert first == first
    assert first != second
