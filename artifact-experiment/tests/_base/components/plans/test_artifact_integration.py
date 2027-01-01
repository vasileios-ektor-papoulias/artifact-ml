from collections.abc import Mapping
from typing import Any

import pytest
from artifact_core.spi.artifact import ArtifactHyperparams
from pytest_mock import MockerFixture

from tests._base.dummy.factories.fixed_signature import FixedSignatureCallbackFactory
from tests._base.dummy.hyperparams.scores import OffsetScoreHyperparams, PowerScoreHyperparams
from tests._base.dummy.plans.scores import ScoresPlan
from tests._base.dummy.resource_spec import DummyResourceSpec
from tests._base.dummy.resources import DummyArtifactResources
from tests._base.dummy.types.scores import DummyScoreType


@pytest.fixture(autouse=True)
def ensure_artifact_registration():
    import tests._base.dummy.artifacts.scores as scores

    _ = scores


@pytest.mark.unit
@pytest.mark.parametrize(
    "overrides, custom_overrides, expected_scores",
    [
        ({}, {}, {"OFFSET_SCORE": 13.0, "POWER_SCORE": 9.0, "CUSTOM_SCORE": 30.0}),
        (
            {DummyScoreType.OFFSET_SCORE: OffsetScoreHyperparams(offset=1.0)},
            {},
            {"OFFSET_SCORE": 4.0, "POWER_SCORE": 9.0, "CUSTOM_SCORE": 30.0},
        ),
        (
            {},
            {"CUSTOM_SCORE": {"factor": 2.0}},
            {"OFFSET_SCORE": 13.0, "POWER_SCORE": 9.0, "CUSTOM_SCORE": 6.0},
        ),
        (
            {
                DummyScoreType.OFFSET_SCORE: OffsetScoreHyperparams(offset=1.0),
                DummyScoreType.POWER_SCORE: PowerScoreHyperparams(exponent=3),
            },
            {"CUSTOM_SCORE": {"factor": 2.0}},
            {"OFFSET_SCORE": 4.0, "POWER_SCORE": 27.0, "CUSTOM_SCORE": 6.0},
        ),
    ],
)
def test_execute_artifacts(
    mocker: MockerFixture,
    overrides: Mapping[DummyScoreType, ArtifactHyperparams],
    custom_overrides: Mapping[str, Mapping[str, Any]],
    expected_scores: dict[str, float],
):
    mocker.patch.object(
        target=ScoresPlan, attribute="_get_score_hyperparams_overrides", return_value=overrides
    )
    mocker.patch.object(
        target=ScoresPlan,
        attribute="_get_custom_score_hyperparams_overrides",
        return_value=custom_overrides,
    )
    plan = ScoresPlan.create(resource_spec=DummyResourceSpec(scale=1.0))
    plan.execute_artifacts(resources=DummyArtifactResources(x=3.0))
    assert dict(plan.scores) == expected_scores


@pytest.mark.unit
@pytest.mark.parametrize(
    "hook, overrides, expected_error, expected_message",
    [
        (
            "_get_score_hyperparams_overrides",
            {DummyScoreType.OFFSET_SCORE: PowerScoreHyperparams(exponent=3)},
            TypeError,
            "Artifact OFFSET_SCORE takes hyperparams of type .*OffsetScoreHyperparams, "
            "got .*PowerScoreHyperparams",
        ),
        (
            "_get_custom_score_hyperparams_overrides",
            {"CUSTOM_SCORE": {"facto": 2.0}},
            ValueError,
            "Error instantiating 'CustomScoreHyperparams'",
        ),
        (
            "_get_custom_score_hyperparams_overrides",
            {"CUSTOM_SCORE": {}},
            ValueError,
            "Error instantiating 'CustomScoreHyperparams'",
        ),
    ],
)
def test_create_refuses_wrong_hyperparams(
    mocker: MockerFixture,
    hook: str,
    overrides: Mapping[Any, Any],
    expected_error: type[Exception],
    expected_message: str,
):
    mocker.patch.object(target=ScoresPlan, attribute=hook, return_value=overrides)
    with pytest.raises(expected_error, match=expected_message):
        ScoresPlan.create(resource_spec=DummyResourceSpec(scale=1.0))


@pytest.mark.unit
def test_factory_without_hyperparams_argument(mocker: MockerFixture):
    mocker.patch.object(
        target=ScoresPlan,
        attribute="_get_callback_factory",
        return_value=FixedSignatureCallbackFactory,
    )
    plan = ScoresPlan.create(resource_spec=DummyResourceSpec(scale=1.0))
    plan.execute_artifacts(resources=DummyArtifactResources(x=3.0))
    assert dict(plan.scores) == {"OFFSET_SCORE": 13.0, "POWER_SCORE": 9.0, "CUSTOM_SCORE": 30.0}
