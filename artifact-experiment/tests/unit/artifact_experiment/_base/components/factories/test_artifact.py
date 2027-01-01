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
from tests._support.dummy.types.array_collections import DummyArrayCollections
from tests._support.dummy.types.arrays import DummyArrays
from tests._support.dummy.types.plot_collections import DummyPlotCollections
from tests._support.dummy.types.plots import DummyPlots
from tests._support.dummy.types.score_collections import DummyScoreCollections
from tests._support.dummy.types.scores import DummyScores

MODALITIES = [
    ("score", DummyScores.OFFSET_SCORE),
    ("array", DummyArrays.FIRST_ARRAY),
    ("plot", DummyPlots.FIRST_PLOT),
    ("score_collection", DummyScoreCollections.FIRST_SCORE_COLLECTION),
    ("array_collection", DummyArrayCollections.FIRST_ARRAY_COLLECTION),
    ("plot_collection", DummyPlotCollections.FIRST_PLOT_COLLECTION),
]


@pytest.mark.parametrize("modality, artifact_type", MODALITIES)
@pytest.mark.parametrize(
    "arguments, expected_hyperparams",
    [
        ({}, None),
        ({"hyperparams": None}, None),
        (
            {"hyperparams": OffsetScoreHyperparams(offset=1.0)},
            OffsetScoreHyperparams(offset=1.0),
        ),
    ],
)
def test_build_callback(
    mocker: MockerFixture,
    modality: str,
    artifact_type: ArtifactType[Any, Any, Any],
    arguments: Mapping[str, Any],
    expected_hyperparams: ArtifactHyperparams | None,
) -> None:
    resource_spec = DummyResourceSpec(scale=1.0)
    artifact_resources = DummyArtifactResources(x=2.0)
    artifact = mocker.Mock(name="artifact", spec_set=Artifact[Any, Any, Any, Any])
    registry = mocker.Mock(name="registry", spec_set=ArtifactRegistry[Any, Any, Any])
    registry.get.return_value = artifact
    mocker.patch.object(
        target=DummyCallbackFactory, attribute=f"_get_{modality}_registry", return_value=registry
    )
    build_callback = getattr(DummyCallbackFactory, f"build_{modality}_callback")
    callback = build_callback(
        **{f"{modality}_type": artifact_type}, resource_spec=resource_spec, **arguments
    )
    registry.get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=expected_hyperparams
    )
    assert callback.base_key == artifact_type.name
    callback.execute(resources=ArtifactCallbackResources(artifact_resources=artifact_resources))
    artifact.compute.assert_called_once_with(resources=artifact_resources)
    assert callback.value is artifact.compute.return_value
