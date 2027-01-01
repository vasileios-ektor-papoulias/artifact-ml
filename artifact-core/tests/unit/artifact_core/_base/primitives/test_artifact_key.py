import pytest
from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_key import ArtifactKey

from tests._support.base.hyperparams.keyed_scores import OffsetScoreHyperparams


@pytest.mark.parametrize("hyperparams_class", [OffsetScoreHyperparams, NoArtifactHyperparams])
def test_hyperparams_class(hyperparams_class: type[ArtifactHyperparams]) -> None:
    key = ArtifactKey(hyperparams_class=hyperparams_class)
    assert key.hyperparams_class is hyperparams_class


def test_keys_with_the_same_hyperparams_class_are_distinct() -> None:
    first = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    second = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    assert first != second
