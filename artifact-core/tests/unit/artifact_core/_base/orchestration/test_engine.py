from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import (
    Array,
    ArrayCollection,
    ArtifactResult,
    Plot,
    PlotCollection,
    ScoreCollection,
)
from matplotlib.figure import Figure
from pytest_mock import MockerFixture, MockType

from tests._support.base.artifacts.base import DummyArtifact
from tests._support.base.artifacts.scores.dummy import DummyScoreHyperparams
from tests._support.base.engine.engine import DummyArtifactEngine
from tests._support.base.registries.base import DummyArtifactRegistry
from tests._support.base.resource_spec import DummyResourceSpec
from tests._support.base.resources import DummyArtifactResources
from tests._support.base.types.array_collections import (
    DummyArrayCollections,
    DummyArrayCollectionType,
)
from tests._support.base.types.arrays import DummyArrays, DummyArrayType
from tests._support.base.types.plot_collections import DummyPlotCollections, DummyPlotCollectionType
from tests._support.base.types.plots import DummyPlots, DummyPlotType
from tests._support.base.types.score_collections import (
    DummyScoreCollections,
    DummyScoreCollectionType,
)
from tests._support.base.types.scores import DummyScores, DummyScoreType


@pytest.fixture
def engine_factory(
    mocker: MockerFixture,
) -> Callable[
    [str, DummyResourceSpec, ArtifactResult],
    tuple[MockType, MockType, MockType, DummyArtifactEngine],
]:
    def _factory(
        modality: str,
        resource_spec: DummyResourceSpec,
        return_value: ArtifactResult,
    ) -> tuple[MockType, MockType, MockType, DummyArtifactEngine]:
        artifact = mocker.Mock(name="artifact", spec_set=DummyArtifact[Any, Any])
        registry = mocker.Mock(name="registry", spec_set=DummyArtifactRegistry[Any])
        other_registry = mocker.Mock(name="other_registry", spec_set=DummyArtifactRegistry[Any])
        artifact.compute.return_value = return_value
        registry.get.return_value = artifact
        registries = {
            f"{modality}_registry": other_registry
            for modality in [
                "score",
                "array",
                "plot",
                "score_collection",
                "array_collection",
                "plot_collection",
            ]
        }
        registries[f"{modality}_registry"] = registry
        engine = DummyArtifactEngine(resource_spec=resource_spec, **registries)
        return artifact, registry, other_registry, engine

    return _factory


@pytest.mark.parametrize(
    "artifact_type, resource_spec, resources, expected_result",
    [
        (
            DummyScores.DUMMY_SCORE_ARTIFACT,
            DummyResourceSpec(scale=1.0),
            DummyArtifactResources(valid=True, x=1),
            1,
        ),
        (
            DummyScores.NO_HYPERPARAMS_ARTIFACT,
            DummyResourceSpec(scale=2.0),
            DummyArtifactResources(valid=True, x=2),
            2,
        ),
        (
            DummyScores.DUMMY_SCORE_ARTIFACT,
            DummyResourceSpec(scale=3.0),
            DummyArtifactResources(valid=False, x=3),
            3,
        ),
    ],
)
def test_produce_score(
    engine_factory: Callable[
        [str, DummyResourceSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyArtifactEngine],
    ],
    artifact_type: DummyScoreType[Any],
    resource_spec: DummyResourceSpec,
    resources: DummyArtifactResources,
    expected_result: float,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "score", resource_spec, expected_result
    )
    result = engine.produce_score(score_type=artifact_type, resources=resources)
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    artifact.compute.assert_called_once_with(resources=resources)
    assert result == expected_result


@pytest.mark.parametrize(
    "artifact_type, resource_spec, resources, expected_result",
    [
        (
            DummyArrays.DUMMY_ARRAY,
            DummyResourceSpec(scale=1.0),
            DummyArtifactResources(valid=True, x=1),
            np.array([1]),
        ),
        (
            DummyArrays.DUMMY_ARRAY,
            DummyResourceSpec(scale=2.0),
            DummyArtifactResources(valid=True, x=10),
            np.array([10, 20]),
        ),
        (
            DummyArrays.DUMMY_ARRAY,
            DummyResourceSpec(scale=3.0),
            DummyArtifactResources(valid=False, x=3),
            np.array([1, 2, 3]),
        ),
    ],
)
def test_produce_array(
    engine_factory: Callable[
        [str, DummyResourceSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyArtifactEngine],
    ],
    artifact_type: DummyArrayType[Any],
    resource_spec: DummyResourceSpec,
    resources: DummyArtifactResources,
    expected_result: Array,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "array", resource_spec, expected_result
    )
    result = engine.produce_array(array_type=artifact_type, resources=resources)
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    artifact.compute.assert_called_once_with(resources=resources)
    assert (result == expected_result).all()


@pytest.mark.parametrize(
    "artifact_type, resource_spec, resources, expected_result",
    [
        (
            DummyPlots.DUMMY_PLOT,
            DummyResourceSpec(scale=1.0),
            DummyArtifactResources(valid=True, x=1),
            Figure(),
        ),
        (
            DummyPlots.DUMMY_PLOT,
            DummyResourceSpec(scale=2.0),
            DummyArtifactResources(valid=True, x=10),
            Figure(),
        ),
        (
            DummyPlots.DUMMY_PLOT,
            DummyResourceSpec(scale=3.0),
            DummyArtifactResources(valid=False, x=3),
            Figure(),
        ),
    ],
)
def test_produce_plot(
    engine_factory: Callable[
        [str, DummyResourceSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyArtifactEngine],
    ],
    artifact_type: DummyPlotType[Any],
    resource_spec: DummyResourceSpec,
    resources: DummyArtifactResources,
    expected_result: Plot,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "plot", resource_spec, expected_result
    )
    result = engine.produce_plot(plot_type=artifact_type, resources=resources)
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    artifact.compute.assert_called_once_with(resources=resources)
    assert result == expected_result


@pytest.mark.parametrize(
    "artifact_type, resource_spec, resources, expected_result",
    [
        (
            DummyScoreCollections.DUMMY_SCORE_COLLECTION,
            DummyResourceSpec(scale=1.0),
            DummyArtifactResources(valid=True, x=1),
            {"item": 1},
        ),
        (
            DummyScoreCollections.DUMMY_SCORE_COLLECTION,
            DummyResourceSpec(scale=2.0),
            DummyArtifactResources(valid=True, x=10),
            {"item": 2},
        ),
        (
            DummyScoreCollections.DUMMY_SCORE_COLLECTION,
            DummyResourceSpec(scale=3.0),
            DummyArtifactResources(valid=False, x=3),
            {"item": 3},
        ),
    ],
)
def test_produce_score_collection(
    engine_factory: Callable[
        [str, DummyResourceSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyArtifactEngine],
    ],
    artifact_type: DummyScoreCollectionType[Any],
    resource_spec: DummyResourceSpec,
    resources: DummyArtifactResources,
    expected_result: ScoreCollection,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "score_collection", resource_spec, expected_result
    )
    result = engine.produce_score_collection(
        score_collection_type=artifact_type, resources=resources
    )
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    artifact.compute.assert_called_once_with(resources=resources)
    assert result == expected_result


@pytest.mark.parametrize(
    "artifact_type, resource_spec, resources, expected_result",
    [
        (
            DummyArrayCollections.DUMMY_ARRAY_COLLECTION,
            DummyResourceSpec(scale=1.0),
            DummyArtifactResources(valid=True, x=1),
            {"item": np.array([1])},
        ),
        (
            DummyArrayCollections.DUMMY_ARRAY_COLLECTION,
            DummyResourceSpec(scale=2.0),
            DummyArtifactResources(valid=True, x=10),
            {"item": np.array([10])},
        ),
        (
            DummyArrayCollections.DUMMY_ARRAY_COLLECTION,
            DummyResourceSpec(scale=3.0),
            DummyArtifactResources(valid=False, x=3),
            {"item": np.array([1, 2, 3])},
        ),
    ],
)
def test_produce_array_collection(
    engine_factory: Callable[
        [str, DummyResourceSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyArtifactEngine],
    ],
    artifact_type: DummyArrayCollectionType[Any],
    resource_spec: DummyResourceSpec,
    resources: DummyArtifactResources,
    expected_result: ArrayCollection,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "array_collection", resource_spec, expected_result
    )
    result = engine.produce_array_collection(
        array_collection_type=artifact_type, resources=resources
    )
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    artifact.compute.assert_called_once_with(resources=resources)
    for array_name in result.keys():
        assert (result[array_name] == expected_result[array_name]).all()


@pytest.mark.parametrize(
    "artifact_type, resource_spec, resources, expected_result",
    [
        (
            DummyPlotCollections.DUMMY_PLOT_COLLECTION,
            DummyResourceSpec(scale=1.0),
            DummyArtifactResources(valid=True, x=1),
            {"item": Figure()},
        ),
        (
            DummyPlotCollections.DUMMY_PLOT_COLLECTION,
            DummyResourceSpec(scale=2.0),
            DummyArtifactResources(valid=True, x=10),
            {"item": Figure()},
        ),
        (
            DummyPlotCollections.DUMMY_PLOT_COLLECTION,
            DummyResourceSpec(scale=3.0),
            DummyArtifactResources(valid=False, x=3),
            {"item": Figure()},
        ),
    ],
)
def test_produce_plot_collection(
    engine_factory: Callable[
        [str, DummyResourceSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyArtifactEngine],
    ],
    artifact_type: DummyPlotCollectionType[Any],
    resource_spec: DummyResourceSpec,
    resources: DummyArtifactResources,
    expected_result: PlotCollection,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "plot_collection", resource_spec, expected_result
    )
    result = engine.produce_plot_collection(plot_collection_type=artifact_type, resources=resources)
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    artifact.compute.assert_called_once_with(resources=resources)
    assert result == expected_result


@pytest.mark.parametrize(
    "modality, expected_result",
    [
        ("score", 1.0),
        ("array", np.array([1])),
        ("plot", Figure()),
        ("score_collection", {"item": 1.0}),
        ("array_collection", {"item": np.array([1])}),
        ("plot_collection", {"item": Figure()}),
    ],
)
def test_produce_with_hyperparams(
    mocker: MockerFixture,
    engine_factory: Callable[
        [str, DummyResourceSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyArtifactEngine],
    ],
    modality: str,
    expected_result: ArtifactResult,
) -> None:
    artifact_type = mocker.sentinel.artifact_type
    resource_spec = DummyResourceSpec(scale=1.0)
    resources = DummyArtifactResources(valid=True, x=1)
    hyperparams = DummyScoreHyperparams(adjust_scale=False)
    artifact, registry, other_registry, engine = engine_factory(
        modality, resource_spec, expected_result
    )
    produce = getattr(engine, f"produce_{modality}")
    result = produce(
        **{f"{modality}_type": artifact_type}, resources=resources, hyperparams=hyperparams
    )
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=hyperparams
    )
    artifact.compute.assert_called_once_with(resources=resources)
    assert result is expected_result


def test_build() -> None:
    resource_spec = DummyResourceSpec(scale=2)
    engine = DummyArtifactEngine.build(resource_spec=resource_spec)
    assert engine.resource_spec is resource_spec
