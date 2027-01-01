from typing import Any

import pytest
from artifact_core.spi.artifact import NO_ARTIFACT_HYPERPARAMS
from artifact_experiment._base.components.plans.hyperparams_override import HyperparamsOverride
from pytest_mock import MockerFixture, MockType

from tests._support.dummy.factories.callback_factory import DummyCallbackFactory
from tests._support.dummy.hyperparams.scores import OffsetScoreHyperparams, PowerScoreHyperparams
from tests._support.dummy.plans.all_modalities import AllModalitiesPlan
from tests._support.dummy.resource_spec import DummyResourceSpec
from tests._support.dummy.types.array_collections import DummyArrayCollections
from tests._support.dummy.types.arrays import DummyArrays
from tests._support.dummy.types.plot_collections import DummyPlotCollections
from tests._support.dummy.types.plots import DummyPlots
from tests._support.dummy.types.score_collections import DummyScoreCollections
from tests._support.dummy.types.scores import DummyScores

SCORE_OVERRIDE = HyperparamsOverride(
    artifact_type=DummyScores.OFFSET_SCORE, hyperparams=OffsetScoreHyperparams(offset=1.0)
)
ARRAY_OVERRIDE = HyperparamsOverride(
    artifact_type=DummyArrays.FIRST_ARRAY, hyperparams=NO_ARTIFACT_HYPERPARAMS
)
PLOT_OVERRIDE = HyperparamsOverride(
    artifact_type=DummyPlots.FIRST_PLOT, hyperparams=NO_ARTIFACT_HYPERPARAMS
)
SCORE_COLLECTION_OVERRIDE = HyperparamsOverride(
    artifact_type=DummyScoreCollections.FIRST_SCORE_COLLECTION, hyperparams=NO_ARTIFACT_HYPERPARAMS
)
ARRAY_COLLECTION_OVERRIDE = HyperparamsOverride(
    artifact_type=DummyArrayCollections.FIRST_ARRAY_COLLECTION, hyperparams=NO_ARTIFACT_HYPERPARAMS
)
PLOT_COLLECTION_OVERRIDE = HyperparamsOverride(
    artifact_type=DummyPlotCollections.FIRST_PLOT_COLLECTION, hyperparams=NO_ARTIFACT_HYPERPARAMS
)
OUTSIDE_SCORE_OVERRIDE = HyperparamsOverride(
    artifact_type=DummyScores.POWER_SCORE, hyperparams=PowerScoreHyperparams(exponent=2)
)
OUTSIDE_ARRAY_OVERRIDE = HyperparamsOverride(
    artifact_type=DummyArrays.SECOND_ARRAY, hyperparams=NO_ARTIFACT_HYPERPARAMS
)
OUTSIDE_PLOT_OVERRIDE = HyperparamsOverride(
    artifact_type=DummyPlots.SECOND_PLOT, hyperparams=NO_ARTIFACT_HYPERPARAMS
)
OUTSIDE_SCORE_COLLECTION_OVERRIDE = HyperparamsOverride(
    artifact_type=DummyScoreCollections.SECOND_SCORE_COLLECTION, hyperparams=NO_ARTIFACT_HYPERPARAMS
)
OUTSIDE_ARRAY_COLLECTION_OVERRIDE = HyperparamsOverride(
    artifact_type=DummyArrayCollections.SECOND_ARRAY_COLLECTION, hyperparams=NO_ARTIFACT_HYPERPARAMS
)
OUTSIDE_PLOT_COLLECTION_OVERRIDE = HyperparamsOverride(
    artifact_type=DummyPlotCollections.SECOND_PLOT_COLLECTION, hyperparams=NO_ARTIFACT_HYPERPARAMS
)
MODALITY_TO_OVERRIDE = {
    "score": SCORE_OVERRIDE,
    "array": ARRAY_OVERRIDE,
    "plot": PLOT_OVERRIDE,
    "score_collection": SCORE_COLLECTION_OVERRIDE,
    "array_collection": ARRAY_COLLECTION_OVERRIDE,
    "plot_collection": PLOT_COLLECTION_OVERRIDE,
}


@pytest.fixture
def resource_spec() -> DummyResourceSpec:
    return DummyResourceSpec(scale=1.0)


@pytest.fixture
def callback_factory(mocker: MockerFixture) -> MockType:
    callback_factory = mocker.Mock(name="callback_factory", spec_set=DummyCallbackFactory)
    mocker.patch.object(
        target=AllModalitiesPlan, attribute="_get_callback_factory", return_value=callback_factory
    )
    return callback_factory


@pytest.mark.parametrize(
    "overridden_modalities",
    [[], *[[modality] for modality in MODALITY_TO_OVERRIDE], list(MODALITY_TO_OVERRIDE)],
)
def test_create_valid(
    mocker: MockerFixture,
    callback_factory: MockType,
    resource_spec: DummyResourceSpec,
    overridden_modalities: list[str],
) -> None:
    mocker.patch.object(
        target=AllModalitiesPlan,
        attribute="_get_hyperparams_overrides",
        return_value=[MODALITY_TO_OVERRIDE[modality] for modality in overridden_modalities],
    )
    AllModalitiesPlan.create(resource_spec=resource_spec)
    for modality, override in MODALITY_TO_OVERRIDE.items():
        build_callback = getattr(callback_factory, f"build_{modality}_callback")
        arguments: dict[str, Any] = {
            f"{modality}_type": override.artifact_type,
            "resource_spec": resource_spec,
            "writer": None,
            "hyperparams": override.hyperparams if modality in overridden_modalities else None,
        }
        build_callback.assert_called_once_with(**arguments)


@pytest.mark.parametrize(
    "overrides, expected_message",
    [
        (
            [SCORE_OVERRIDE, OUTSIDE_SCORE_OVERRIDE],
            r"outside the plan: \[DummyScores\.POWER_SCORE\]",
        ),
        (
            [SCORE_OVERRIDE, OUTSIDE_ARRAY_OVERRIDE],
            r"outside the plan: \[DummyArrays\.SECOND_ARRAY\]",
        ),
        (
            [SCORE_OVERRIDE, OUTSIDE_PLOT_OVERRIDE],
            r"outside the plan: \[DummyPlots\.SECOND_PLOT\]",
        ),
        (
            [SCORE_OVERRIDE, OUTSIDE_SCORE_COLLECTION_OVERRIDE],
            r"outside the plan: \[DummyScoreCollections\.SECOND_SCORE_COLLECTION\]",
        ),
        (
            [SCORE_OVERRIDE, OUTSIDE_ARRAY_COLLECTION_OVERRIDE],
            r"outside the plan: \[DummyArrayCollections\.SECOND_ARRAY_COLLECTION\]",
        ),
        (
            [SCORE_OVERRIDE, OUTSIDE_PLOT_COLLECTION_OVERRIDE],
            r"outside the plan: \[DummyPlotCollections\.SECOND_PLOT_COLLECTION\]",
        ),
        (
            [SCORE_OVERRIDE, ARRAY_OVERRIDE, SCORE_OVERRIDE],
            r"More than one hyperparams override for artifacts: \[DummyScores\.OFFSET_SCORE\]",
        ),
    ],
)
def test_create_raises(
    mocker: MockerFixture,
    callback_factory: MockType,
    resource_spec: DummyResourceSpec,
    overrides: list[HyperparamsOverride],
    expected_message: str,
) -> None:
    mocker.patch.object(
        target=AllModalitiesPlan, attribute="_get_hyperparams_overrides", return_value=overrides
    )
    with pytest.raises(ValueError, match=expected_message):
        AllModalitiesPlan.create(resource_spec=resource_spec)
