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
from artifact_core._domains.dataset_comparison.artifact import DatasetComparisonArtifactResources
from matplotlib.figure import Figure
from pytest_mock import MockerFixture, MockType

from tests._support.dataset_comparison.artifacts.base import DummyDatasetComparisonArtifact
from tests._support.dataset_comparison.engine.engine import DummyDatasetComparisonEngine
from tests._support.dataset_comparison.registries.base import DummyDatasetComparisonRegistry
from tests._support.dataset_comparison.resource_spec import DummyDatasetSpec
from tests._support.dataset_comparison.resources import DummyDataset
from tests._support.dataset_comparison.types.array_collections import (
    DummyDatasetComparisonArrayCollections,
    DummyDatasetComparisonArrayCollectionType,
)
from tests._support.dataset_comparison.types.arrays import (
    DummyDatasetComparisonArrays,
    DummyDatasetComparisonArrayType,
)
from tests._support.dataset_comparison.types.plot_collections import (
    DummyDatasetComparisonPlotCollections,
    DummyDatasetComparisonPlotCollectionType,
)
from tests._support.dataset_comparison.types.plots import (
    DummyDatasetComparisonPlots,
    DummyDatasetComparisonPlotType,
)
from tests._support.dataset_comparison.types.score_collections import (
    DummyDatasetComparisonScoreCollections,
    DummyDatasetComparisonScoreCollectionType,
)
from tests._support.dataset_comparison.types.scores import (
    DummyDatasetComparisonScores,
    DummyDatasetComparisonScoreType,
)


@pytest.fixture
def engine_factory(
    mocker: MockerFixture,
) -> Callable[
    [str, DummyDatasetSpec, ArtifactResult],
    tuple[MockType, MockType, MockType, DummyDatasetComparisonEngine],
]:
    def _factory(
        modality: str,
        resource_spec: DummyDatasetSpec,
        return_value: ArtifactResult,
    ) -> tuple[MockType, MockType, MockType, DummyDatasetComparisonEngine]:
        artifact = mocker.Mock(name="artifact", spec_set=DummyDatasetComparisonArtifact[Any, Any])
        registry = mocker.Mock(name="registry", spec_set=DummyDatasetComparisonRegistry[Any])
        other_registry = mocker.Mock(
            name="other_registry", spec_set=DummyDatasetComparisonRegistry[Any]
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
        engine = DummyDatasetComparisonEngine(resource_spec=resource_spec, **registries)
        return artifact, registry, other_registry, engine

    return _factory


@pytest.mark.parametrize(
    "artifact_type, resource_spec, dataset_real, dataset_synthetic, expected_result",
    [
        (
            DummyDatasetComparisonScores.DUMMY_SCORE,
            DummyDatasetSpec(scale=1.0),
            DummyDataset(x=1),
            DummyDataset(x=1),
            1,
        ),
        (
            DummyDatasetComparisonScores.DUMMY_SCORE,
            DummyDatasetSpec(scale=2.0),
            DummyDataset(x=2),
            DummyDataset(x=2),
            2,
        ),
        (
            DummyDatasetComparisonScores.DUMMY_SCORE,
            DummyDatasetSpec(scale=3.0),
            DummyDataset(x=3),
            DummyDataset(x=3),
            3,
        ),
    ],
)
def test_produce_dataset_comparison_score(
    engine_factory: Callable[
        [str, DummyDatasetSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyDatasetComparisonEngine],
    ],
    artifact_type: DummyDatasetComparisonScoreType[Any],
    resource_spec: DummyDatasetSpec,
    dataset_real: DummyDataset,
    dataset_synthetic: DummyDataset,
    expected_result: Score,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "score", resource_spec, expected_result
    )
    resources = DatasetComparisonArtifactResources(
        dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
    )
    result = engine.produce_dataset_comparison_score(
        score_type=artifact_type, dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
    )
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    artifact.compute.assert_called_once_with(resources=resources)
    assert result == expected_result


@pytest.mark.parametrize(
    "artifact_type, resource_spec, dataset_real, dataset_synthetic, expected_result",
    [
        (
            DummyDatasetComparisonArrays.DUMMY_ARRAY,
            DummyDatasetSpec(scale=1.0),
            DummyDataset(x=1),
            DummyDataset(x=1),
            np.array([1]),
        ),
        (
            DummyDatasetComparisonArrays.DUMMY_ARRAY,
            DummyDatasetSpec(scale=2.0),
            DummyDataset(x=2),
            DummyDataset(x=2),
            np.array([2]),
        ),
        (
            DummyDatasetComparisonArrays.DUMMY_ARRAY,
            DummyDatasetSpec(scale=3.0),
            DummyDataset(x=3),
            DummyDataset(x=3),
            np.array([3]),
        ),
    ],
)
def test_produce_dataset_comparison_array(
    engine_factory: Callable[
        [str, DummyDatasetSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyDatasetComparisonEngine],
    ],
    artifact_type: DummyDatasetComparisonArrayType[Any],
    resource_spec: DummyDatasetSpec,
    dataset_real: DummyDataset,
    dataset_synthetic: DummyDataset,
    expected_result: Array,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "array", resource_spec, expected_result
    )
    resources = DatasetComparisonArtifactResources(
        dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
    )
    result = engine.produce_dataset_comparison_array(
        array_type=artifact_type, dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
    )
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    artifact.compute.assert_called_once_with(resources=resources)
    assert (result == expected_result).all()


@pytest.mark.parametrize(
    "artifact_type, resource_spec, dataset_real, dataset_synthetic, expected_result",
    [
        (
            DummyDatasetComparisonPlots.DUMMY_PLOT,
            DummyDatasetSpec(scale=1.0),
            DummyDataset(x=1),
            DummyDataset(x=1),
            Figure(),
        ),
        (
            DummyDatasetComparisonPlots.DUMMY_PLOT,
            DummyDatasetSpec(scale=2.0),
            DummyDataset(x=2),
            DummyDataset(x=2),
            Figure(),
        ),
        (
            DummyDatasetComparisonPlots.DUMMY_PLOT,
            DummyDatasetSpec(scale=3.0),
            DummyDataset(x=3),
            DummyDataset(x=3),
            Figure(),
        ),
    ],
)
def test_produce_dataset_comparison_plot(
    engine_factory: Callable[
        [str, DummyDatasetSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyDatasetComparisonEngine],
    ],
    artifact_type: DummyDatasetComparisonPlotType[Any],
    resource_spec: DummyDatasetSpec,
    dataset_real: DummyDataset,
    dataset_synthetic: DummyDataset,
    expected_result: Plot,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "plot", resource_spec, expected_result
    )
    resources = DatasetComparisonArtifactResources(
        dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
    )
    result = engine.produce_dataset_comparison_plot(
        plot_type=artifact_type, dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
    )
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    artifact.compute.assert_called_once_with(resources=resources)
    assert result == expected_result


@pytest.mark.parametrize(
    "artifact_type, resource_spec, dataset_real, dataset_synthetic, expected_result",
    [
        (
            DummyDatasetComparisonScoreCollections.DUMMY_SCORE_COLLECTION,
            DummyDatasetSpec(scale=1.0),
            DummyDataset(x=1),
            DummyDataset(x=1),
            {"item": 1},
        ),
        (
            DummyDatasetComparisonScoreCollections.DUMMY_SCORE_COLLECTION,
            DummyDatasetSpec(scale=2.0),
            DummyDataset(x=2),
            DummyDataset(x=2),
            {"item": 2},
        ),
        (
            DummyDatasetComparisonScoreCollections.DUMMY_SCORE_COLLECTION,
            DummyDatasetSpec(scale=3.0),
            DummyDataset(x=3),
            DummyDataset(x=3),
            {"item": 3},
        ),
    ],
)
def test_produce_dataset_comparison_score_collection(
    engine_factory: Callable[
        [str, DummyDatasetSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyDatasetComparisonEngine],
    ],
    artifact_type: DummyDatasetComparisonScoreCollectionType[Any],
    resource_spec: DummyDatasetSpec,
    dataset_real: DummyDataset,
    dataset_synthetic: DummyDataset,
    expected_result: ScoreCollection,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "score_collection", resource_spec, expected_result
    )
    resources = DatasetComparisonArtifactResources(
        dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
    )
    result = engine.produce_dataset_comparison_score_collection(
        score_collection_type=artifact_type,
        dataset_real=dataset_real,
        dataset_synthetic=dataset_synthetic,
    )
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    artifact.compute.assert_called_once_with(resources=resources)
    assert result == expected_result


@pytest.mark.parametrize(
    "artifact_type, resource_spec, dataset_real, dataset_synthetic, expected_result",
    [
        (
            DummyDatasetComparisonArrayCollections.DUMMY_ARRAY_COLLECTION,
            DummyDatasetSpec(scale=1.0),
            DummyDataset(x=1),
            DummyDataset(x=1),
            {"item": np.array([1])},
        ),
        (
            DummyDatasetComparisonArrayCollections.DUMMY_ARRAY_COLLECTION,
            DummyDatasetSpec(scale=2.0),
            DummyDataset(x=2),
            DummyDataset(x=2),
            {"item": np.array([2])},
        ),
        (
            DummyDatasetComparisonArrayCollections.DUMMY_ARRAY_COLLECTION,
            DummyDatasetSpec(scale=3.0),
            DummyDataset(x=3),
            DummyDataset(x=3),
            {"item": np.array([3])},
        ),
    ],
)
def test_produce_dataset_comparison_array_collection(
    engine_factory: Callable[
        [str, DummyDatasetSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyDatasetComparisonEngine],
    ],
    artifact_type: DummyDatasetComparisonArrayCollectionType[Any],
    resource_spec: DummyDatasetSpec,
    dataset_real: DummyDataset,
    dataset_synthetic: DummyDataset,
    expected_result: ArrayCollection,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "array_collection", resource_spec, expected_result
    )
    resources = DatasetComparisonArtifactResources(
        dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
    )
    result = engine.produce_dataset_comparison_array_collection(
        array_collection_type=artifact_type,
        dataset_real=dataset_real,
        dataset_synthetic=dataset_synthetic,
    )
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    artifact.compute.assert_called_once_with(resources=resources)
    for array_name in result.keys():
        assert (result[array_name] == expected_result[array_name]).all()


@pytest.mark.parametrize(
    "artifact_type, resource_spec, dataset_real, dataset_synthetic, expected_result",
    [
        (
            DummyDatasetComparisonPlotCollections.DUMMY_PLOT_COLLECTION,
            DummyDatasetSpec(scale=1.0),
            DummyDataset(x=1),
            DummyDataset(x=1),
            {"item": Figure()},
        ),
        (
            DummyDatasetComparisonPlotCollections.DUMMY_PLOT_COLLECTION,
            DummyDatasetSpec(scale=2.0),
            DummyDataset(x=2),
            DummyDataset(x=2),
            {"item": Figure()},
        ),
        (
            DummyDatasetComparisonPlotCollections.DUMMY_PLOT_COLLECTION,
            DummyDatasetSpec(scale=3.0),
            DummyDataset(x=3),
            DummyDataset(x=3),
            {"item": Figure()},
        ),
    ],
)
def test_produce_dataset_comparison_plot_collection(
    engine_factory: Callable[
        [str, DummyDatasetSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyDatasetComparisonEngine],
    ],
    artifact_type: DummyDatasetComparisonPlotCollectionType[Any],
    resource_spec: DummyDatasetSpec,
    dataset_real: DummyDataset,
    dataset_synthetic: DummyDataset,
    expected_result: PlotCollection,
) -> None:
    artifact, registry, other_registry, engine = engine_factory(
        "plot_collection", resource_spec, expected_result
    )
    resources = DatasetComparisonArtifactResources(
        dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
    )
    result = engine.produce_dataset_comparison_plot_collection(
        plot_collection_type=artifact_type,
        dataset_real=dataset_real,
        dataset_synthetic=dataset_synthetic,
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
        [str, DummyDatasetSpec, ArtifactResult],
        tuple[MockType, MockType, MockType, DummyDatasetComparisonEngine],
    ],
    modality: str,
    expected_result: ArtifactResult,
) -> None:
    artifact_type = mocker.sentinel.artifact_type
    resource_spec = DummyDatasetSpec(scale=1.0)
    dataset_real, dataset_synthetic = DummyDataset(x=1), DummyDataset(x=2)
    artifact, registry, other_registry, engine = engine_factory(
        modality, resource_spec, expected_result
    )
    produce = getattr(engine, f"produce_dataset_comparison_{modality}")
    result = produce(
        **{f"{modality}_type": artifact_type},
        dataset_real=dataset_real,
        dataset_synthetic=dataset_synthetic,
        hyperparams=NO_ARTIFACT_HYPERPARAMS,
    )
    other_registry.get.assert_not_called()
    registry.get.assert_called_once_with(
        artifact_type=artifact_type,
        resource_spec=resource_spec,
        hyperparams=NO_ARTIFACT_HYPERPARAMS,
    )
    artifact.compute.assert_called_once_with(
        resources=DatasetComparisonArtifactResources(
            dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
        )
    )
    assert result is expected_result
