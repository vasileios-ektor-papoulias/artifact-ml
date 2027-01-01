from typing import Any

import pytest
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.orchestration.registry import ArtifactRegistry
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core.regression._engine.engine import RegressionEngine
from artifact_core.regression._registries.array_collections import RegressionArrayCollectionRegistry
from artifact_core.regression._registries.arrays import RegressionArrayRegistry
from artifact_core.regression._registries.plot_collections import RegressionPlotCollectionRegistry
from artifact_core.regression._registries.plots import RegressionPlotRegistry
from artifact_core.regression._registries.score_collections import RegressionScoreCollectionRegistry
from artifact_core.regression._registries.scores import RegressionScoreRegistry
from artifact_core.regression._resources import RegressionArtifactResources
from artifact_core.regression._types.array_collections import RegressionArrayCollectionType
from artifact_core.regression._types.arrays import RegressionArrays
from artifact_core.regression._types.plot_collections import RegressionPlotCollectionType
from artifact_core.regression._types.plots import RegressionPlots
from artifact_core.regression._types.score_collections import RegressionScoreCollections
from artifact_core.regression._types.scores import RegressionScores
from pytest_mock import MockerFixture

# Any, because mypy checks an unpacked dictionary against every parameter.
VALUES: dict[str, Any] = {"true": {0: 1.0, 1: 2.0}, "predicted": {0: 1.5, 1: 2.5}}


@pytest.mark.parametrize("hyperparams", [None, "hyperparams"])
@pytest.mark.parametrize(
    "modality, artifact_type, registry",
    [
        ("score", RegressionScores.MAE, RegressionScoreRegistry),
        ("array", RegressionArrays.RESIDUAL_QQ, RegressionArrayRegistry),
        ("plot", RegressionPlots.RESIDUAL_QQ, RegressionPlotRegistry),
        (
            "score_collection",
            RegressionScoreCollections.RESIDUAL_STATS,
            RegressionScoreCollectionRegistry,
        ),
        (
            "array_collection",
            RegressionArrayCollectionType(hyperparams_class=NoArtifactHyperparams),
            RegressionArrayCollectionRegistry,
        ),
        (
            "plot_collection",
            RegressionPlotCollectionType(hyperparams_class=NoArtifactHyperparams),
            RegressionPlotCollectionRegistry,
        ),
    ],
)
def test_produce(
    mocker: MockerFixture,
    resource_spec: TargetSpecProtocol,
    modality: str,
    artifact_type: ArtifactType[Any, Any, Any],
    registry: type[ArtifactRegistry[Any, Any, Any]],
    hyperparams: Any,  # handed on as it is
) -> None:
    artifact = mocker.Mock()
    get = mocker.patch.object(target=registry, attribute="get", return_value=artifact)
    engine = RegressionEngine.build(resource_spec=resource_spec)
    produce = getattr(engine, f"produce_regression_{modality}")
    result = produce(**{f"{modality}_type": artifact_type}, **VALUES, hyperparams=hyperparams)
    assert result is artifact.compute.return_value
    get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=hyperparams
    )
    resources = artifact.compute.call_args.kwargs["resources"]
    expected = RegressionArtifactResources.from_spec(target_spec=resource_spec, **VALUES)
    assert resources.serialize() == expected.serialize()
