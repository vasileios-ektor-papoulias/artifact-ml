from typing import Any

import pytest
from artifact_experiment._base.components.plans.hyperparams_override import HyperparamsOverride

from tests._support.dummy.hyperparams.scores import OffsetScoreHyperparams
from tests._support.dummy.types.scores import DummyScores


def test_properties() -> None:
    hyperparams = OffsetScoreHyperparams(offset=1.0)
    override = HyperparamsOverride(artifact_type=DummyScores.OFFSET_SCORE, hyperparams=hyperparams)
    assert override.artifact_type is DummyScores.OFFSET_SCORE
    assert override.hyperparams is hyperparams


def test_init_raises() -> None:
    # The annotation lets None past the checkers.
    hyperparams: Any = None
    with pytest.raises(TypeError, match="override for artifact OFFSET_SCORE .* got None"):
        HyperparamsOverride(artifact_type=DummyScores.OFFSET_SCORE, hyperparams=hyperparams)
