from collections.abc import Sequence
from typing import Any

import pytest
from artifact_experiment.spi.plans import HyperparamsOverride
from pytest_mock import MockerFixture

from tests._support.dummy.hyperparams.scores import (
    CustomScoreHyperparams,
    OffsetScoreHyperparams,
    PowerScoreHyperparams,
)
from tests._support.dummy.plans.scores import ScoresPlan
from tests._support.dummy.resource_spec import DummyResourceSpec
from tests._support.dummy.resources import DummyArtifactResources
from tests._support.dummy.types.scores import CustomScores, DummyScores

OFFSET_OVERRIDE = HyperparamsOverride(
    artifact_type=DummyScores.OFFSET_SCORE, hyperparams=OffsetScoreHyperparams(offset=1.0)
)
POWER_OVERRIDE = HyperparamsOverride(
    artifact_type=DummyScores.POWER_SCORE, hyperparams=PowerScoreHyperparams(exponent=3)
)
CUSTOM_OVERRIDE = HyperparamsOverride(
    artifact_type=CustomScores.CUSTOM_SCORE, hyperparams=CustomScoreHyperparams(factor=2.0)
)


@pytest.fixture(autouse=True)
def ensure_artifact_registration():
    import tests._support.dummy.artifacts.scores as scores

    _ = scores


@pytest.mark.parametrize(
    "overrides, expected_scores",
    [
        ([], {"OFFSET_SCORE": 13.0, "POWER_SCORE": 9.0, "CUSTOM_SCORE": 30.0}),
        ([OFFSET_OVERRIDE], {"OFFSET_SCORE": 4.0, "POWER_SCORE": 9.0, "CUSTOM_SCORE": 30.0}),
        ([CUSTOM_OVERRIDE], {"OFFSET_SCORE": 13.0, "POWER_SCORE": 9.0, "CUSTOM_SCORE": 6.0}),
        (
            [CUSTOM_OVERRIDE, POWER_OVERRIDE, OFFSET_OVERRIDE],
            {"OFFSET_SCORE": 4.0, "POWER_SCORE": 27.0, "CUSTOM_SCORE": 6.0},
        ),
    ],
)
def test_execute_artifacts(
    mocker: MockerFixture,
    overrides: Sequence[HyperparamsOverride],
    expected_scores: dict[str, float],
) -> None:
    mocker.patch.object(
        target=ScoresPlan, attribute="_get_hyperparams_overrides", return_value=overrides
    )
    plan = ScoresPlan.create(resource_spec=DummyResourceSpec(scale=1.0))
    plan.execute_artifacts(resources=DummyArtifactResources(x=3.0))
    assert dict(plan.scores) == expected_scores
    assert list(plan.scores) == ["OFFSET_SCORE", "POWER_SCORE", "CUSTOM_SCORE"]


def test_create_refuses_hyperparams_of_another_class(mocker: MockerFixture) -> None:
    # The annotation lets hyperparameters of another class past the checkers.
    hyperparams: Any = PowerScoreHyperparams(exponent=3)
    override = HyperparamsOverride(artifact_type=DummyScores.OFFSET_SCORE, hyperparams=hyperparams)
    mocker.patch.object(
        target=ScoresPlan, attribute="_get_hyperparams_overrides", return_value=[override]
    )
    with pytest.raises(
        TypeError,
        match="Artifact OFFSET_SCORE takes hyperparams of type .*OffsetScoreHyperparams, "
        "got .*PowerScoreHyperparams",
    ):
        ScoresPlan.create(resource_spec=DummyResourceSpec(scale=1.0))
