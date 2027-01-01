from typing import Any, Dict, List, Union
from unittest.mock import MagicMock

import pytest
from artifact_core.spi.artifact import NO_ARTIFACT_HYPERPARAMS
from artifact_core.spi.orchestration import ArtifactType
from pytest_mock import MockerFixture

from tests._base.dummy.factories.callback_factory import DummyCallbackFactory
from tests._base.dummy.plans.all_modalities import AllModalitiesPlan
from tests._base.dummy.resource_spec import DummyResourceSpec
from tests._base.dummy.types.array_collections import DummyArrayCollectionType
from tests._base.dummy.types.arrays import DummyArrayType
from tests._base.dummy.types.plot_collections import DummyPlotCollectionType
from tests._base.dummy.types.plots import DummyPlotType
from tests._base.dummy.types.score_collections import DummyScoreCollectionType
from tests._base.dummy.types.scores import DummyScoreType

MODALITIES = [
    ("score", DummyScoreType.OFFSET_SCORE, "CUSTOM_SCORE"),
    ("array", DummyArrayType.FIRST_ARRAY, "CUSTOM_ARRAY"),
    ("plot", DummyPlotType.FIRST_PLOT, "CUSTOM_PLOT"),
    (
        "score_collection",
        DummyScoreCollectionType.FIRST_SCORE_COLLECTION,
        "CUSTOM_SCORE_COLLECTION",
    ),
    (
        "array_collection",
        DummyArrayCollectionType.FIRST_ARRAY_COLLECTION,
        "CUSTOM_ARRAY_COLLECTION",
    ),
    ("plot_collection", DummyPlotCollectionType.FIRST_PLOT_COLLECTION, "CUSTOM_PLOT_COLLECTION"),
]


@pytest.fixture
def resource_spec() -> DummyResourceSpec:
    return DummyResourceSpec(scale=1.0)


@pytest.fixture
def callback_factory(mocker: MockerFixture) -> MagicMock:
    callback_factory = mocker.Mock(name="callback_factory", spec_set=DummyCallbackFactory)
    mocker.patch.object(
        target=AllModalitiesPlan, attribute="_get_callback_factory", return_value=callback_factory
    )
    return callback_factory


def _get_build_arguments(callback_factory: MagicMock, modality: str) -> List[Dict[str, Any]]:
    build_callback = getattr(callback_factory, f"build_{modality}_callback")
    return [call.kwargs for call in build_callback.call_args_list]


@pytest.mark.unit
@pytest.mark.parametrize("modality, artifact_type, custom_artifact_type", MODALITIES)
def test_create_without_overrides(
    callback_factory: MagicMock,
    resource_spec: DummyResourceSpec,
    modality: str,
    artifact_type: ArtifactType,
    custom_artifact_type: str,
):
    AllModalitiesPlan.create(resource_spec=resource_spec)
    assert _get_build_arguments(callback_factory=callback_factory, modality=modality) == [
        {f"{modality}_type": requested_type, "resource_spec": resource_spec, "writer": None}
        for requested_type in (artifact_type, custom_artifact_type)
    ]


@pytest.mark.unit
@pytest.mark.parametrize("modality, artifact_type, custom_artifact_type", MODALITIES)
def test_create_with_override(
    mocker: MockerFixture,
    callback_factory: MagicMock,
    resource_spec: DummyResourceSpec,
    modality: str,
    artifact_type: ArtifactType,
    custom_artifact_type: str,
):
    mocker.patch.object(
        target=AllModalitiesPlan,
        attribute=f"_get_{modality}_hyperparams_overrides",
        return_value={artifact_type: NO_ARTIFACT_HYPERPARAMS},
    )
    AllModalitiesPlan.create(resource_spec=resource_spec)
    arguments, custom_arguments = _get_build_arguments(
        callback_factory=callback_factory, modality=modality
    )
    assert arguments[f"{modality}_type"] is artifact_type
    assert arguments["hyperparams"] is NO_ARTIFACT_HYPERPARAMS
    assert custom_arguments[f"{modality}_type"] == custom_artifact_type
    assert "hyperparams" not in custom_arguments


@pytest.mark.unit
@pytest.mark.parametrize("modality, artifact_type, custom_artifact_type", MODALITIES)
def test_create_with_custom_override(
    mocker: MockerFixture,
    callback_factory: MagicMock,
    resource_spec: DummyResourceSpec,
    modality: str,
    artifact_type: ArtifactType,
    custom_artifact_type: str,
):
    mocker.patch.object(
        target=AllModalitiesPlan,
        attribute=f"_get_custom_{modality}_hyperparams_overrides",
        return_value={custom_artifact_type: {"threshold": 0.5}},
    )
    AllModalitiesPlan.create(resource_spec=resource_spec)
    arguments, custom_arguments = _get_build_arguments(
        callback_factory=callback_factory, modality=modality
    )
    assert arguments[f"{modality}_type"] is artifact_type
    assert "hyperparams" not in arguments
    assert custom_arguments[f"{modality}_type"] == custom_artifact_type
    assert custom_arguments["hyperparams"] == {"threshold": 0.5}


@pytest.mark.unit
@pytest.mark.parametrize(
    "hook, artifact_type",
    [
        ("_get_score_hyperparams_overrides", DummyScoreType.POWER_SCORE),
        ("_get_array_hyperparams_overrides", DummyArrayType.SECOND_ARRAY),
        ("_get_plot_hyperparams_overrides", DummyPlotType.SECOND_PLOT),
        (
            "_get_score_collection_hyperparams_overrides",
            DummyScoreCollectionType.SECOND_SCORE_COLLECTION,
        ),
        (
            "_get_array_collection_hyperparams_overrides",
            DummyArrayCollectionType.SECOND_ARRAY_COLLECTION,
        ),
        (
            "_get_plot_collection_hyperparams_overrides",
            DummyPlotCollectionType.SECOND_PLOT_COLLECTION,
        ),
        ("_get_custom_score_hyperparams_overrides", "UNLISTED_SCORE"),
        ("_get_custom_array_hyperparams_overrides", "UNLISTED_ARRAY"),
        ("_get_custom_plot_hyperparams_overrides", "UNLISTED_PLOT"),
        ("_get_custom_score_collection_hyperparams_overrides", "UNLISTED_SCORE_COLLECTION"),
        ("_get_custom_array_collection_hyperparams_overrides", "UNLISTED_ARRAY_COLLECTION"),
        ("_get_custom_plot_collection_hyperparams_overrides", "UNLISTED_PLOT_COLLECTION"),
    ],
)
def test_create_refuses_override_outside_plan(
    mocker: MockerFixture,
    callback_factory: MagicMock,
    resource_spec: DummyResourceSpec,
    hook: str,
    artifact_type: Union[ArtifactType, str],
):
    name = artifact_type if isinstance(artifact_type, str) else artifact_type.name
    mocker.patch.object(target=AllModalitiesPlan, attribute=hook, return_value={artifact_type: {}})
    with pytest.raises(
        ValueError,
        match=rf"Hyperparams overrides for artifacts outside the plan: \['{name}'\]",
    ):
        AllModalitiesPlan.create(resource_spec=resource_spec)
