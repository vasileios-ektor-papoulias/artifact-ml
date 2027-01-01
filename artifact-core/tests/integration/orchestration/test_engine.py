from typing import Any

import pytest

from tests._support.base.artifacts.scores.custom import CustomScores
from tests._support.base.artifacts.scores.dummy import DummyScoreArtifact
from tests._support.base.artifacts.scores.no_hyperparams import NoHyperparamsArtifact
from tests._support.base.engine.engine import DummyArtifactEngine
from tests._support.base.hyperparams.scores import DummyScoreHyperparams
from tests._support.base.resource_spec import DummyResourceSpec
from tests._support.base.resources import DummyArtifactResources
from tests._support.base.types.scores import DummyScores, DummyScoreType

REGISTERED_ARTIFACTS = (DummyScoreArtifact, NoHyperparamsArtifact)


@pytest.mark.parametrize(
    "score_type, resource_spec, resources, expected_result",
    [
        (
            DummyScores.DUMMY_SCORE_ARTIFACT,
            DummyResourceSpec(scale=1),
            DummyArtifactResources(valid=True, x=1),
            1,
        ),
        (
            DummyScores.DUMMY_SCORE_ARTIFACT,
            DummyResourceSpec(scale=2),
            DummyArtifactResources(valid=True, x=1),
            2,
        ),
        (
            DummyScores.DUMMY_SCORE_ARTIFACT,
            DummyResourceSpec(scale=2),
            DummyArtifactResources(valid=True, x=2),
            4,
        ),
        (
            DummyScores.NO_HYPERPARAMS_ARTIFACT,
            DummyResourceSpec(scale=1),
            DummyArtifactResources(valid=True, x=1),
            1,
        ),
        (
            DummyScores.NO_HYPERPARAMS_ARTIFACT,
            DummyResourceSpec(scale=2),
            DummyArtifactResources(valid=True, x=2),
            4,
        ),
        (
            CustomScores.CUSTOM_SCORE_ARTIFACT,
            DummyResourceSpec(scale=1),
            DummyArtifactResources(valid=True, x=100),
            0,
        ),
    ],
)
def test_produce_score(
    score_type: DummyScoreType[Any],
    resource_spec: DummyResourceSpec,
    resources: DummyArtifactResources,
    expected_result: float,
) -> None:
    engine = DummyArtifactEngine.build(resource_spec=resource_spec)
    result = engine.produce_score(score_type=score_type, resources=resources)
    assert result == expected_result


def test_produce_score_with_hyperparams() -> None:
    engine = DummyArtifactEngine.build(resource_spec=DummyResourceSpec(scale=2))

    def produce(hyperparams: DummyScoreHyperparams | None = None) -> float:
        return engine.produce_score(
            score_type=DummyScores.DUMMY_SCORE_ARTIFACT,
            resources=DummyArtifactResources(valid=True, x=3),
            hyperparams=hyperparams,
        )

    assert produce(hyperparams=DummyScoreHyperparams(adjust_scale=False)) == 3
    assert produce(hyperparams=DummyScoreHyperparams(adjust_scale=True)) == 6
    assert produce() == 6


@pytest.mark.parametrize(
    "score_type, resource_spec, resources",
    [
        (
            DummyScores.DUMMY_SCORE_ARTIFACT,
            DummyResourceSpec(scale=1),
            DummyArtifactResources(valid=False, x=1),
        ),
        (
            DummyScores.NO_HYPERPARAMS_ARTIFACT,
            DummyResourceSpec(scale=2),
            DummyArtifactResources(valid=False, x=1),
        ),
    ],
)
def test_produce_score_invalid_resources(
    score_type: DummyScoreType[Any],
    resource_spec: DummyResourceSpec,
    resources: DummyArtifactResources,
) -> None:
    engine = DummyArtifactEngine.build(resource_spec=resource_spec)
    with pytest.raises(ValueError, match="Invalid Resources"):
        engine.produce_score(score_type=score_type, resources=resources)
