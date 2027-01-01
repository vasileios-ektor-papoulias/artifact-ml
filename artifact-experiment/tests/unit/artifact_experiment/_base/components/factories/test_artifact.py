from collections.abc import Mapping
from typing import Any

import pytest
from artifact_core.spi.artifact import Artifact, ArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactRegistry, ArtifactType
from artifact_experiment._base.components.resources.artifact import ArtifactCallbackResources
from pytest_mock import MockerFixture

from tests._support.dummy.factories.callback_factory import DummyCallbackFactory
from tests._support.dummy.hyperparams.scores import OffsetScoreHyperparams
from tests._support.dummy.resource_spec import DummyResourceSpec
from tests._support.dummy.resources import DummyArtifactResources
from tests._support.dummy.types.array_collections import DummyArrayCollectionType
from tests._support.dummy.types.arrays import DummyArrayType
from tests._support.dummy.types.plot_collections import DummyPlotCollectionType
from tests._support.dummy.types.plots import DummyPlotType
from tests._support.dummy.types.score_collections import DummyScoreCollectionType
from tests._support.dummy.types.scores import DummyScoreType

MODALITIES = [
    ("score", DummyScoreType.OFFSET_SCORE),
    ("array", DummyArrayType.FIRST_ARRAY),
    ("plot", DummyPlotType.FIRST_PLOT),
    ("score_collection", DummyScoreCollectionType.FIRST_SCORE_COLLECTION),
    ("array_collection", DummyArrayCollectionType.FIRST_ARRAY_COLLECTION),
    ("plot_collection", DummyPlotCollectionType.FIRST_PLOT_COLLECTION),
]


@pytest.mark.parametrize("modality, artifact_type", MODALITIES)
@pytest.mark.parametrize("by_name", [False, True])
@pytest.mark.parametrize(
    "arguments, expected_hyperparams",
    [
        ({}, None),
        ({"hyperparams": None}, None),
        (
            {"hyperparams": OffsetScoreHyperparams(offset=1.0)},
            OffsetScoreHyperparams(offset=1.0),
        ),
        ({"hyperparams": {"offset": 1.0}}, {"offset": 1.0}),
    ],
)
def test_build_callback(
    mocker: MockerFixture,
    modality: str,
    artifact_type: ArtifactType,
    by_name: bool,
    arguments: Mapping[str, Any],
    expected_hyperparams: ArtifactHyperparams | Mapping[str, Any] | None,
) -> None:
    requested_type = artifact_type.name if by_name else artifact_type
    resource_spec = DummyResourceSpec(scale=1.0)
    artifact_resources = DummyArtifactResources(x=2.0)
    artifact = mocker.Mock(name="artifact", spec_set=Artifact[Any, Any, Any, Any])
    registry = mocker.Mock(name="registry", spec_set=ArtifactRegistry[Any, Any, Any, Any])
    registry.get.return_value = artifact
    mocker.patch.object(
        target=DummyCallbackFactory, attribute=f"_get_{modality}_registry", return_value=registry
    )
    build_callback = getattr(DummyCallbackFactory, f"build_{modality}_callback")
    callback = build_callback(
        **{f"{modality}_type": requested_type}, resource_spec=resource_spec, **arguments
    )
    registry.get.assert_called_once_with(
        artifact_type=requested_type, resource_spec=resource_spec, hyperparams=expected_hyperparams
    )
    assert callback.base_key == artifact_type.name
    callback.execute(resources=ArtifactCallbackResources(artifact_resources=artifact_resources))
    artifact.compute.assert_called_once_with(resources=artifact_resources)
    assert callback.value is artifact.compute.return_value
