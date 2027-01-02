from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from artifact_core._base.core.hyperparams import NO_ARTIFACT_HYPERPARAMS
from artifact_core._base.typing.artifact_result import (
    Array,
    ArrayCollection,
    ArtifactResult,
    Plot,
    PlotCollection,
    Score,
    ScoreCollection,
)
from artifact_core._domains.regression.resources import GenericRegressionArtifactResources
from artifact_core._utils.collections.entity_store import IdentifierType
from matplotlib.figure import Figure
from pytest_mock import MockerFixture, MockType

from tests._support.regression.artifacts.base import DummyRegressionArtifact
from tests._support.regression.engine.engine import DummyRegressionEngine
from tests._support.regression.registries.base import DummyRegressionRegistry
from tests._support.regression.resource_spec import DummyTargetSpec
from tests._support.regression.stores import make_target_store
from tests._support.regression.types.array_collections import (
    DummyRegressionArrayCollections,
    DummyRegressionArrayCollectionType,
)
from tests._support.regression.types.arrays import (
    DummyRegressionArrays,
    DummyRegressionArrayType,
)
from tests._support.regression.types.plot_collections import (
    DummyRegressionPlotCollections,
    DummyRegressionPlotCollectionType,
)
from tests._support.regression.types.plots import (
    DummyRegressionPlots,
    DummyRegressionPlotType,
)
from tests._support.regression.types.score_collections import (
    DummyRegressionScoreCollections,
    DummyRegressionScoreCollectionType,
)
from tests._support.regression.types.scores import (
    DummyRegressionScores,
    DummyRegressionScoreType,
)


@pytest.fixture
def id_to_true() -> dict[IdentifierType, float]:
    return {0: 1.0, 1: 2.0}


@pytest.fixture
def id_to_predicted() -> dict[IdentifierType, float]:
    return {0: 1.5, 1: 2.0}


@pytest.fixture
def engine_factory(
    mocker: MockerFixture,
) -> Callable[
    [str, DummyTargetSpec, ArtifactResult],
    tuple[MockType, MockType, MockType, DummyRegressionEngine],
]:
    def _factory(
        modality: str,
        resource_spec: DummyTargetSpec,
        return_value: ArtifactResult,
    ) -> tuple[MockType, MockType, MockType, DummyRegressionEngine]:
        artifact = mocker.Mock(name="artifact", spec_set=DummyRegressionArtifact[Any, Any])
        registry = mocker.Mock(name="registry", spec_set=DummyRegressionRegistry[Any])
        other_registry = mocker.Mock(name="other_registry", spec_set=DummyRegressionRegistry[Any])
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
        engine = DummyRegressionEngine(resource_spec=resource_spec, **registries)
        return artifact, registry, other_registry, engine

    return _factory


@pytest.mark.parametrize(
    "artifact_type, resource_spec, expected_result",
    [
        (
            DummyRegressionScores.DUMMY_SCORE,
            DummyTargetSpec(target_name="target"),
            1,
        ),
        (
            DummyRegressionScores.DUMMY_SCORE,
            DummyTargetSpec(target_name="label"),
            2,
        ),
        (
            DummyRegressionScores.DUMMY_SCORE,
            DummyTargetSpec(target_name="class"),
            3,
        ),
    ],
)
def test_produce_generic_regression_score(
    engine_factory: Callable[
        [str, DummyTargetSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyRegressionEngine],
    ],
    id_to_true: dict[IdentifierType, float],
    id_to_predicted: dict[IdentifierType, float],
    artifact_type: DummyRegressionScoreType[Any],
    resource_spec: DummyTargetSpec,
    expected_result: Score,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "score", resource_spec, expected_result
    )
    true_store = make_target_store(target_spec=resource_spec, id_to_value=id_to_true)
    predicted_store = make_target_store(target_spec=resource_spec, id_to_value=id_to_predicted)
    resources = GenericRegressionArtifactResources(
        true_store=true_store, predicted_store=predicted_store
    )
    result = engine.produce_generic_regression_score(
        score_type=artifact_type,
        true_store=true_store,
        predicted_store=predicted_store,
    )
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    artifact.compute.assert_called_once_with(resources=resources)
    assert result == expected_result


@pytest.mark.parametrize(
    "artifact_type, resource_spec, expected_result",
    [
        (
            DummyRegressionArrays.DUMMY_ARRAY,
            DummyTargetSpec(target_name="target"),
            np.array([1]),
        ),
        (
            DummyRegressionArrays.DUMMY_ARRAY,
            DummyTargetSpec(target_name="label"),
            np.array([2]),
        ),
        (
            DummyRegressionArrays.DUMMY_ARRAY,
            DummyTargetSpec(target_name="class"),
            np.array([3]),
        ),
    ],
)
def test_produce_generic_regression_array(
    engine_factory: Callable[
        [str, DummyTargetSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyRegressionEngine],
    ],
    id_to_true: dict[IdentifierType, float],
    id_to_predicted: dict[IdentifierType, float],
    artifact_type: DummyRegressionArrayType[Any],
    resource_spec: DummyTargetSpec,
    expected_result: Array,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "array", resource_spec, expected_result
    )
    true_store = make_target_store(target_spec=resource_spec, id_to_value=id_to_true)
    predicted_store = make_target_store(target_spec=resource_spec, id_to_value=id_to_predicted)
    resources = GenericRegressionArtifactResources(
        true_store=true_store, predicted_store=predicted_store
    )
    result = engine.produce_generic_regression_array(
        array_type=artifact_type,
        true_store=true_store,
        predicted_store=predicted_store,
    )
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    artifact.compute.assert_called_once_with(resources=resources)
    assert (result == expected_result).all()


@pytest.mark.parametrize(
    "artifact_type, resource_spec, expected_result",
    [
        (
            DummyRegressionPlots.DUMMY_PLOT,
            DummyTargetSpec(target_name="target"),
            Figure(),
        ),
        (
            DummyRegressionPlots.DUMMY_PLOT,
            DummyTargetSpec(target_name="label"),
            Figure(),
        ),
        (
            DummyRegressionPlots.DUMMY_PLOT,
            DummyTargetSpec(target_name="class"),
            Figure(),
        ),
    ],
)
def test_produce_generic_regression_plot(
    engine_factory: Callable[
        [str, DummyTargetSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyRegressionEngine],
    ],
    id_to_true: dict[IdentifierType, float],
    id_to_predicted: dict[IdentifierType, float],
    artifact_type: DummyRegressionPlotType[Any],
    resource_spec: DummyTargetSpec,
    expected_result: Plot,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "plot", resource_spec, expected_result
    )
    true_store = make_target_store(target_spec=resource_spec, id_to_value=id_to_true)
    predicted_store = make_target_store(target_spec=resource_spec, id_to_value=id_to_predicted)
    resources = GenericRegressionArtifactResources(
        true_store=true_store, predicted_store=predicted_store
    )
    result = engine.produce_generic_regression_plot(
        plot_type=artifact_type,
        true_store=true_store,
        predicted_store=predicted_store,
    )
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    artifact.compute.assert_called_once_with(resources=resources)
    assert result == expected_result


@pytest.mark.parametrize(
    "artifact_type, resource_spec, expected_result",
    [
        (
            DummyRegressionScoreCollections.DUMMY_SCORE_COLLECTION,
            DummyTargetSpec(target_name="target"),
            {"item": 1},
        ),
        (
            DummyRegressionScoreCollections.DUMMY_SCORE_COLLECTION,
            DummyTargetSpec(target_name="label"),
            {"item": 2},
        ),
        (
            DummyRegressionScoreCollections.DUMMY_SCORE_COLLECTION,
            DummyTargetSpec(target_name="class"),
            {"item": 3},
        ),
    ],
)
def test_produce_generic_regression_score_collection(
    engine_factory: Callable[
        [str, DummyTargetSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyRegressionEngine],
    ],
    id_to_true: dict[IdentifierType, float],
    id_to_predicted: dict[IdentifierType, float],
    artifact_type: DummyRegressionScoreCollectionType[Any],
    resource_spec: DummyTargetSpec,
    expected_result: ScoreCollection,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "score_collection", resource_spec, expected_result
    )
    true_store = make_target_store(target_spec=resource_spec, id_to_value=id_to_true)
    predicted_store = make_target_store(target_spec=resource_spec, id_to_value=id_to_predicted)
    resources = GenericRegressionArtifactResources(
        true_store=true_store, predicted_store=predicted_store
    )
    result = engine.produce_generic_regression_score_collection(
        score_collection_type=artifact_type,
        true_store=true_store,
        predicted_store=predicted_store,
    )
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    artifact.compute.assert_called_once_with(resources=resources)
    assert result == expected_result


@pytest.mark.parametrize(
    "artifact_type, resource_spec, expected_result",
    [
        (
            DummyRegressionArrayCollections.DUMMY_ARRAY_COLLECTION,
            DummyTargetSpec(target_name="target"),
            {"item": np.array([1])},
        ),
        (
            DummyRegressionArrayCollections.DUMMY_ARRAY_COLLECTION,
            DummyTargetSpec(target_name="label"),
            {"item": np.array([2])},
        ),
        (
            DummyRegressionArrayCollections.DUMMY_ARRAY_COLLECTION,
            DummyTargetSpec(target_name="class"),
            {"item": np.array([3])},
        ),
    ],
)
def test_produce_generic_regression_array_collection(
    engine_factory: Callable[
        [str, DummyTargetSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyRegressionEngine],
    ],
    id_to_true: dict[IdentifierType, float],
    id_to_predicted: dict[IdentifierType, float],
    artifact_type: DummyRegressionArrayCollectionType[Any],
    resource_spec: DummyTargetSpec,
    expected_result: ArrayCollection,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "array_collection", resource_spec, expected_result
    )
    true_store = make_target_store(target_spec=resource_spec, id_to_value=id_to_true)
    predicted_store = make_target_store(target_spec=resource_spec, id_to_value=id_to_predicted)
    resources = GenericRegressionArtifactResources(
        true_store=true_store, predicted_store=predicted_store
    )
    result = engine.produce_generic_regression_array_collection(
        array_collection_type=artifact_type,
        true_store=true_store,
        predicted_store=predicted_store,
    )
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    artifact.compute.assert_called_once_with(resources=resources)
    for array_name in result.keys():
        assert (result[array_name] == expected_result[array_name]).all()


@pytest.mark.parametrize(
    "artifact_type, resource_spec, expected_result",
    [
        (
            DummyRegressionPlotCollections.DUMMY_PLOT_COLLECTION,
            DummyTargetSpec(target_name="target"),
            {"item": Figure()},
        ),
        (
            DummyRegressionPlotCollections.DUMMY_PLOT_COLLECTION,
            DummyTargetSpec(target_name="label"),
            {"item": Figure()},
        ),
        (
            DummyRegressionPlotCollections.DUMMY_PLOT_COLLECTION,
            DummyTargetSpec(target_name="class"),
            {"item": Figure()},
        ),
    ],
)
def test_produce_generic_regression_plot_collection(
    engine_factory: Callable[
        [str, DummyTargetSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyRegressionEngine],
    ],
    id_to_true: dict[IdentifierType, float],
    id_to_predicted: dict[IdentifierType, float],
    artifact_type: DummyRegressionPlotCollectionType[Any],
    resource_spec: DummyTargetSpec,
    expected_result: PlotCollection,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "plot_collection", resource_spec, expected_result
    )
    true_store = make_target_store(target_spec=resource_spec, id_to_value=id_to_true)
    predicted_store = make_target_store(target_spec=resource_spec, id_to_value=id_to_predicted)
    resources = GenericRegressionArtifactResources(
        true_store=true_store, predicted_store=predicted_store
    )
    result = engine.produce_generic_regression_plot_collection(
        plot_collection_type=artifact_type,
        true_store=true_store,
        predicted_store=predicted_store,
    )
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
        [str, DummyTargetSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyRegressionEngine],
    ],
    id_to_true: dict[IdentifierType, float],
    id_to_predicted: dict[IdentifierType, float],
    modality: str,
    expected_result: ArtifactResult,
) -> None:
    artifact_type = mocker.sentinel.artifact_type
    resource_spec = DummyTargetSpec(target_name="target")
    true_store = make_target_store(target_spec=resource_spec, id_to_value=id_to_true)
    predicted_store = make_target_store(target_spec=resource_spec, id_to_value=id_to_predicted)
    artifact, registry, other_registry, engine = engine_factory(
        modality, resource_spec, expected_result
    )
    produce = getattr(engine, f"produce_generic_regression_{modality}")
    result = produce(
        **{f"{modality}_type": artifact_type},
        true_store=true_store,
        predicted_store=predicted_store,
        hyperparams=NO_ARTIFACT_HYPERPARAMS,
    )
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type,
        resource_spec=resource_spec,
        hyperparams=NO_ARTIFACT_HYPERPARAMS,
    )
    artifact.compute.assert_called_once_with(
        resources=GenericRegressionArtifactResources(
            true_store=true_store, predicted_store=predicted_store
        )
    )
    assert result is expected_result
