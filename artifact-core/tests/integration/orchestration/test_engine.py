from collections.abc import Mapping
from typing import Any

import pytest

from tests._support.base.engine.engine import DummyArtifactEngine
from tests._support.base.resource_spec import DummyResourceSpec
from tests._support.base.resources import DummyArtifactResources
from tests._support.base.types.scores import DummyScoreType


@pytest.fixture
def ensure_artifact_registration():
    from tests._support.base.artifacts.scores.custom import (
        CustomScoreArtifact,
        CustomScoreHyperparams,
    )
    from tests._support.base.artifacts.scores.dummy import DummyScoreArtifact, DummyScoreHyperparams
    from tests._support.base.artifacts.scores.no_hyperparams import NoHyperparamsArtifact

    _ = CustomScoreArtifact, CustomScoreHyperparams
    _ = DummyScoreArtifact, DummyScoreHyperparams
    _ = NoHyperparamsArtifact
    yield


@pytest.mark.parametrize(
    "score_type, resource_spec, resources, expected_result",
    [
        (
            DummyScoreType.DUMMY_SCORE_ARTIFACT,
            DummyResourceSpec(scale=1),
            DummyArtifactResources(valid=True, x=1),
            1,
        ),
        (
            DummyScoreType.DUMMY_SCORE_ARTIFACT,
            DummyResourceSpec(scale=2),
            DummyArtifactResources(valid=True, x=1),
            2,
        ),
        (
            DummyScoreType.DUMMY_SCORE_ARTIFACT,
            DummyResourceSpec(scale=2),
            DummyArtifactResources(valid=True, x=2),
            4,
        ),
        (
            DummyScoreType.NO_HYPERPARAMS_ARTIFACT,
            DummyResourceSpec(scale=1),
            DummyArtifactResources(valid=True, x=1),
            1,
        ),
        (
            DummyScoreType.NO_HYPERPARAMS_ARTIFACT,
            DummyResourceSpec(scale=2),
            DummyArtifactResources(valid=True, x=2),
            4,
        ),
        (
            "CUSTOM_SCORE_ARTIFACT",
            DummyResourceSpec(scale=1),
            DummyArtifactResources(valid=True, x=100),
            0,
        ),
    ],
)
def test_produce_score(
    ensure_artifact_registration,
    score_type: DummyScoreType,
    resource_spec: DummyResourceSpec,
    resources: DummyArtifactResources,
    expected_result: float,
) -> None:
    engine = DummyArtifactEngine.build(resource_spec=resource_spec)
    result = engine.produce_score(score_type=score_type, resources=resources)
    assert result == expected_result


@pytest.mark.parametrize(
    "score_type", [DummyScoreType.DUMMY_SCORE_ARTIFACT, "DUMMY_SCORE_ARTIFACT"]
)
def test_produce_score_with_hyperparams(ensure_artifact_registration, score_type: Any) -> None:
    from tests._support.base.artifacts.scores.dummy import DummyScoreHyperparams

    engine = DummyArtifactEngine.build(resource_spec=DummyResourceSpec(scale=2))
    resources = DummyArtifactResources(valid=True, x=3)

    def produce(
        hyperparams: DummyScoreHyperparams | Mapping[str, Any] | None = None,
    ) -> float:
        return engine.produce_score(
            score_type=score_type, resources=resources, hyperparams=hyperparams
        )

    assert produce(hyperparams=DummyScoreHyperparams(adjust_scale=False)) == 3
    assert produce(hyperparams=DummyScoreHyperparams(adjust_scale=True)) == 6
    assert produce(hyperparams={"adjust_scale": False}) == 3
    assert produce() == 6


@pytest.mark.parametrize(
    "score_type, resource_spec, resources",
    [
        (
            DummyScoreType.DUMMY_SCORE_ARTIFACT,
            DummyResourceSpec(scale=1),
            DummyArtifactResources(valid=False, x=1),
        ),
        (
            DummyScoreType.NO_HYPERPARAMS_ARTIFACT,
            DummyResourceSpec(scale=2),
            DummyArtifactResources(valid=False, x=1),
        ),
    ],
)
def test_produce_score_invalid_resources(
    ensure_artifact_registration,
    score_type: DummyScoreType,
    resource_spec: DummyResourceSpec,
    resources: DummyArtifactResources,
) -> None:
    engine = DummyArtifactEngine.build(resource_spec=resource_spec)
    with pytest.raises(ValueError, match="Invalid Resources"):
        engine.produce_score(score_type=score_type, resources=resources)
