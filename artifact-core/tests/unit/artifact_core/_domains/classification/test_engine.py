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
from artifact_core._domains.classification.resources import ClassificationArtifactResources
from artifact_core._utils.collections.entity_store import IdentifierType
from matplotlib.figure import Figure
from pytest_mock import MockerFixture, MockType

from tests._support.classification.artifacts.base import DummyClassificationArtifact
from tests._support.classification.engine.engine import DummyClassificationEngine
from tests._support.classification.registries.base import DummyClassificationRegistry
from tests._support.classification.resource_spec import DummyClassSpec
from tests._support.classification.stores import (
    make_class_store,
    make_classification_results,
)
from tests._support.classification.types.array_collections import (
    DummyClassificationArrayCollections,
    DummyClassificationArrayCollectionType,
)
from tests._support.classification.types.arrays import (
    DummyClassificationArrays,
    DummyClassificationArrayType,
)
from tests._support.classification.types.plot_collections import (
    DummyClassificationPlotCollections,
    DummyClassificationPlotCollectionType,
)
from tests._support.classification.types.plots import (
    DummyClassificationPlots,
    DummyClassificationPlotType,
)
from tests._support.classification.types.score_collections import (
    DummyClassificationScoreCollections,
    DummyClassificationScoreCollectionType,
)
from tests._support.classification.types.scores import (
    DummyClassificationScores,
    DummyClassificationScoreType,
)


@pytest.fixture
def id_to_class_idx() -> dict[IdentifierType, int]:
    return {0: 0, 1: 1}


@pytest.fixture
def id_to_predicted_class_idx() -> dict[IdentifierType, int]:
    return {0: 0, 1: 1}


@pytest.fixture
def engine_factory(
    mocker: MockerFixture,
) -> Callable[
    [str, DummyClassSpec, ArtifactResult],
    tuple[MockType, MockType, MockType, DummyClassificationEngine],
]:
    def _factory(
        modality: str,
        resource_spec: DummyClassSpec,
        return_value: ArtifactResult,
    ) -> tuple[MockType, MockType, MockType, DummyClassificationEngine]:
        artifact = mocker.Mock(name="artifact", spec_set=DummyClassificationArtifact[Any, Any])
        registry = mocker.Mock(name="registry", spec_set=DummyClassificationRegistry[Any])
        other_registry = mocker.Mock(
            name="other_registry", spec_set=DummyClassificationRegistry[Any]
        )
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
        engine = DummyClassificationEngine(resource_spec=resource_spec, **registries)
        return artifact, registry, other_registry, engine

    return _factory


@pytest.mark.parametrize(
    "artifact_type, resource_spec, expected_result",
    [
        (
            DummyClassificationScores.DUMMY_SCORE,
            DummyClassSpec(class_names=["cat", "dog"], label_name="target"),
            1,
        ),
        (
            DummyClassificationScores.DUMMY_SCORE,
            DummyClassSpec(class_names=["a", "b", "c"], label_name="label"),
            2,
        ),
        (
            DummyClassificationScores.DUMMY_SCORE,
            DummyClassSpec(class_names=["x", "y"], label_name="class"),
            3,
        ),
    ],
)
def test_produce_classification_score(
    engine_factory: Callable[
        [str, DummyClassSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyClassificationEngine],
    ],
    id_to_class_idx: dict[IdentifierType, int],
    id_to_predicted_class_idx: dict[IdentifierType, int],
    artifact_type: DummyClassificationScoreType[Any],
    resource_spec: DummyClassSpec,
    expected_result: Score,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "score", resource_spec, expected_result
    )
    true_class_store = make_class_store(resource_spec, id_to_class_idx)
    classification_results = make_classification_results(resource_spec, id_to_predicted_class_idx)
    resources = ClassificationArtifactResources(
        true_class_store=true_class_store, classification_results=classification_results
    )
    result = engine.produce_classification_score(
        score_type=artifact_type,
        true_class_store=true_class_store,
        classification_results=classification_results,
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
            DummyClassificationArrays.DUMMY_ARRAY,
            DummyClassSpec(class_names=["cat", "dog"], label_name="target"),
            np.array([1]),
        ),
        (
            DummyClassificationArrays.DUMMY_ARRAY,
            DummyClassSpec(class_names=["a", "b", "c"], label_name="label"),
            np.array([2]),
        ),
        (
            DummyClassificationArrays.DUMMY_ARRAY,
            DummyClassSpec(class_names=["x", "y"], label_name="class"),
            np.array([3]),
        ),
    ],
)
def test_produce_classification_array(
    engine_factory: Callable[
        [str, DummyClassSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyClassificationEngine],
    ],
    id_to_class_idx: dict[IdentifierType, int],
    id_to_predicted_class_idx: dict[IdentifierType, int],
    artifact_type: DummyClassificationArrayType[Any],
    resource_spec: DummyClassSpec,
    expected_result: Array,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "array", resource_spec, expected_result
    )
    true_class_store = make_class_store(resource_spec, id_to_class_idx)
    classification_results = make_classification_results(resource_spec, id_to_predicted_class_idx)
    resources = ClassificationArtifactResources(
        true_class_store=true_class_store, classification_results=classification_results
    )
    result = engine.produce_classification_array(
        array_type=artifact_type,
        true_class_store=true_class_store,
        classification_results=classification_results,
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
            DummyClassificationPlots.DUMMY_PLOT,
            DummyClassSpec(class_names=["cat", "dog"], label_name="target"),
            Figure(),
        ),
        (
            DummyClassificationPlots.DUMMY_PLOT,
            DummyClassSpec(class_names=["a", "b", "c"], label_name="label"),
            Figure(),
        ),
        (
            DummyClassificationPlots.DUMMY_PLOT,
            DummyClassSpec(class_names=["x", "y"], label_name="class"),
            Figure(),
        ),
    ],
)
def test_produce_classification_plot(
    engine_factory: Callable[
        [str, DummyClassSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyClassificationEngine],
    ],
    id_to_class_idx: dict[IdentifierType, int],
    id_to_predicted_class_idx: dict[IdentifierType, int],
    artifact_type: DummyClassificationPlotType[Any],
    resource_spec: DummyClassSpec,
    expected_result: Plot,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "plot", resource_spec, expected_result
    )
    true_class_store = make_class_store(resource_spec, id_to_class_idx)
    classification_results = make_classification_results(resource_spec, id_to_predicted_class_idx)
    resources = ClassificationArtifactResources(
        true_class_store=true_class_store, classification_results=classification_results
    )
    result = engine.produce_classification_plot(
        plot_type=artifact_type,
        true_class_store=true_class_store,
        classification_results=classification_results,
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
            DummyClassificationScoreCollections.DUMMY_SCORE_COLLECTION,
            DummyClassSpec(class_names=["cat", "dog"], label_name="target"),
            {"item": 1},
        ),
        (
            DummyClassificationScoreCollections.DUMMY_SCORE_COLLECTION,
            DummyClassSpec(class_names=["a", "b", "c"], label_name="label"),
            {"item": 2},
        ),
        (
            DummyClassificationScoreCollections.DUMMY_SCORE_COLLECTION,
            DummyClassSpec(class_names=["x", "y"], label_name="class"),
            {"item": 3},
        ),
    ],
)
def test_produce_classification_score_collection(
    engine_factory: Callable[
        [str, DummyClassSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyClassificationEngine],
    ],
    id_to_class_idx: dict[IdentifierType, int],
    id_to_predicted_class_idx: dict[IdentifierType, int],
    artifact_type: DummyClassificationScoreCollectionType[Any],
    resource_spec: DummyClassSpec,
    expected_result: ScoreCollection,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "score_collection", resource_spec, expected_result
    )
    true_class_store = make_class_store(resource_spec, id_to_class_idx)
    classification_results = make_classification_results(resource_spec, id_to_predicted_class_idx)
    resources = ClassificationArtifactResources(
        true_class_store=true_class_store, classification_results=classification_results
    )
    result = engine.produce_classification_score_collection(
        score_collection_type=artifact_type,
        true_class_store=true_class_store,
        classification_results=classification_results,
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
            DummyClassificationArrayCollections.DUMMY_ARRAY_COLLECTION,
            DummyClassSpec(class_names=["cat", "dog"], label_name="target"),
            {"item": np.array([1])},
        ),
        (
            DummyClassificationArrayCollections.DUMMY_ARRAY_COLLECTION,
            DummyClassSpec(class_names=["a", "b", "c"], label_name="label"),
            {"item": np.array([2])},
        ),
        (
            DummyClassificationArrayCollections.DUMMY_ARRAY_COLLECTION,
            DummyClassSpec(class_names=["x", "y"], label_name="class"),
            {"item": np.array([3])},
        ),
    ],
)
def test_produce_classification_array_collection(
    engine_factory: Callable[
        [str, DummyClassSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyClassificationEngine],
    ],
    id_to_class_idx: dict[IdentifierType, int],
    id_to_predicted_class_idx: dict[IdentifierType, int],
    artifact_type: DummyClassificationArrayCollectionType[Any],
    resource_spec: DummyClassSpec,
    expected_result: ArrayCollection,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "array_collection", resource_spec, expected_result
    )
    true_class_store = make_class_store(resource_spec, id_to_class_idx)
    classification_results = make_classification_results(resource_spec, id_to_predicted_class_idx)
    resources = ClassificationArtifactResources(
        true_class_store=true_class_store, classification_results=classification_results
    )
    result = engine.produce_classification_array_collection(
        array_collection_type=artifact_type,
        true_class_store=true_class_store,
        classification_results=classification_results,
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
            DummyClassificationPlotCollections.DUMMY_PLOT_COLLECTION,
            DummyClassSpec(class_names=["cat", "dog"], label_name="target"),
            {"item": Figure()},
        ),
        (
            DummyClassificationPlotCollections.DUMMY_PLOT_COLLECTION,
            DummyClassSpec(class_names=["a", "b", "c"], label_name="label"),
            {"item": Figure()},
        ),
        (
            DummyClassificationPlotCollections.DUMMY_PLOT_COLLECTION,
            DummyClassSpec(class_names=["x", "y"], label_name="class"),
            {"item": Figure()},
        ),
    ],
)
def test_produce_classification_plot_collection(
    engine_factory: Callable[
        [str, DummyClassSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyClassificationEngine],
    ],
    id_to_class_idx: dict[IdentifierType, int],
    id_to_predicted_class_idx: dict[IdentifierType, int],
    artifact_type: DummyClassificationPlotCollectionType[Any],
    resource_spec: DummyClassSpec,
    expected_result: PlotCollection,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "plot_collection", resource_spec, expected_result
    )
    true_class_store = make_class_store(resource_spec, id_to_class_idx)
    classification_results = make_classification_results(resource_spec, id_to_predicted_class_idx)
    resources = ClassificationArtifactResources(
        true_class_store=true_class_store, classification_results=classification_results
    )
    result = engine.produce_classification_plot_collection(
        plot_collection_type=artifact_type,
        true_class_store=true_class_store,
        classification_results=classification_results,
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
        [str, DummyClassSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyClassificationEngine],
    ],
    id_to_class_idx: dict[IdentifierType, int],
    id_to_predicted_class_idx: dict[IdentifierType, int],
    modality: str,
    expected_result: ArtifactResult,
) -> None:
    artifact_type = mocker.sentinel.artifact_type
    resource_spec = DummyClassSpec(class_names=["cat", "dog"], label_name="target")
    true_class_store = make_class_store(resource_spec, id_to_class_idx)
    classification_results = make_classification_results(resource_spec, id_to_predicted_class_idx)
    artifact, registry, other_registry, engine = engine_factory(
        modality, resource_spec, expected_result
    )
    produce = getattr(engine, f"produce_classification_{modality}")
    result = produce(
        **{f"{modality}_type": artifact_type},
        true_class_store=true_class_store,
        classification_results=classification_results,
        hyperparams=NO_ARTIFACT_HYPERPARAMS,
    )
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type,
        resource_spec=resource_spec,
        hyperparams=NO_ARTIFACT_HYPERPARAMS,
    )
    artifact.compute.assert_called_once_with(
        resources=ClassificationArtifactResources(
            true_class_store=true_class_store, classification_results=classification_results
        )
    )
    assert result is expected_result
