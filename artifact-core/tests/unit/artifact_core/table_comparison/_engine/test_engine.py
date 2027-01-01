from typing import Any

import numpy as np
import pandas as pd
import pytest
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog
from artifact_core._base.typing.artifact_result import Array
from artifact_core._domains.dataset_comparison.artifact import DatasetComparisonArtifactResources
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol
from artifact_core.table_comparison._artifacts.array_collections.descriptive_stats import (
    FirstQuartileJuxtapositionArrays,
    MaxJuxtapositionArrays,
    MeanJuxtapositionArrays,
    MedianJuxtapositionArrays,
    MinJuxtapositionArrays,
    STDJuxtapositionArrays,
    ThirdQuartileJuxtapositionArrays,
    VarianceJuxtapositionArrays,
)
from artifact_core.table_comparison._artifacts.base import (
    TableComparisonArray,
    TableComparisonArtifact,
)
from artifact_core.table_comparison._artifacts.plot_collections.cdf import CDFPlots
from artifact_core.table_comparison._artifacts.plot_collections.correlations import (
    CorrelationHeatmaps,
)
from artifact_core.table_comparison._artifacts.plot_collections.pdf import PDFPlots
from artifact_core.table_comparison._artifacts.plots.cdf import CDFPlot
from artifact_core.table_comparison._artifacts.plots.correlations import (
    CorrelationHeatmapJuxtapositionPlot,
)
from artifact_core.table_comparison._artifacts.plots.descriptive_stats import (
    DescriptiveStatsAlignmentPlot,
    FirstQuartileAlignmentPlot,
    MaxAlignmentPlot,
    MeanAlignmentPlot,
    MedianAlignmentPlot,
    MinAlignmentPlot,
    STDAlignmentPlot,
    ThirdQuartileAlignmentPlot,
    VarianceAlignmentPlot,
)
from artifact_core.table_comparison._artifacts.plots.pca import PCAJuxtapositionPlot
from artifact_core.table_comparison._artifacts.plots.pdf import PDFPlot
from artifact_core.table_comparison._artifacts.plots.truncated_svd import (
    TruncatedSVDJuxtapositionPlot,
)
from artifact_core.table_comparison._artifacts.plots.tsne import TSNEJuxtapositionPlot
from artifact_core.table_comparison._artifacts.score_collections.js import JSDistanceScores
from artifact_core.table_comparison._artifacts.scores.correlation import CorrelationDistanceScore
from artifact_core.table_comparison._artifacts.scores.mean_js import MeanJSDistanceScore
from artifact_core.table_comparison._engine.engine import (
    TableComparisonArrayCollectionRegistry,
    TableComparisonArrayRegistry,
    TableComparisonEngine,
    TableComparisonPlotCollectionRegistry,
    TableComparisonPlotRegistry,
    TableComparisonScoreCollectionRegistry,
    TableComparisonScoreRegistry,
)
from artifact_core.table_comparison._types.array_collections import (
    TableComparisonArrayCollections,
    TableComparisonArrayCollectionType,
)
from artifact_core.table_comparison._types.arrays import TableComparisonArrayType
from artifact_core.table_comparison._types.plot_collections import (
    TableComparisonPlotCollections,
    TableComparisonPlotCollectionType,
)
from artifact_core.table_comparison._types.plots import (
    TableComparisonPlots,
    TableComparisonPlotType,
)
from artifact_core.table_comparison._types.score_collections import (
    TableComparisonScoreCollections,
    TableComparisonScoreCollectionType,
)
from artifact_core.table_comparison._types.scores import (
    TableComparisonScores,
    TableComparisonScoreType,
)
from matplotlib.figure import Figure
from pytest_mock import MockerFixture


class CustomArray(TableComparisonArray[NoArtifactHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> Array:
        return dataset_real.to_numpy()


class CustomArrays(ArtifactCatalog):
    CUSTOM_ARRAY = TableComparisonArrayType(hyperparams_class=NoArtifactHyperparams)


SCORE_TEST_CASES = [
    (TableComparisonScores.MEAN_JS_DISTANCE, MeanJSDistanceScore, 0.123),
    (TableComparisonScores.CORRELATION_DISTANCE, CorrelationDistanceScore, 0.456),
]

ARRAY_TEST_CASES = [(CustomArrays.CUSTOM_ARRAY, CustomArray, np.array([[1, 2], [3, 4]]))]

PLOT_TEST_CASES = [
    (TableComparisonPlots.PDF, PDFPlot),
    (TableComparisonPlots.CDF, CDFPlot),
    (TableComparisonPlots.DESCRIPTIVE_STATS_ALIGNMENT, DescriptiveStatsAlignmentPlot),
    (TableComparisonPlots.MEAN_ALIGNMENT, MeanAlignmentPlot),
    (TableComparisonPlots.STD_ALIGNMENT, STDAlignmentPlot),
    (TableComparisonPlots.VARIANCE_ALIGNMENT, VarianceAlignmentPlot),
    (TableComparisonPlots.MEDIAN_ALIGNMENT, MedianAlignmentPlot),
    (TableComparisonPlots.FIRST_QUARTILE_ALIGNMENT, FirstQuartileAlignmentPlot),
    (TableComparisonPlots.THIRD_QUARTILE_ALIGNMENT, ThirdQuartileAlignmentPlot),
    (TableComparisonPlots.MIN_ALIGNMENT, MinAlignmentPlot),
    (TableComparisonPlots.MAX_ALIGNMENT, MaxAlignmentPlot),
    (
        TableComparisonPlots.CORRELATION_HEATMAP_JUXTAPOSITION,
        CorrelationHeatmapJuxtapositionPlot,
    ),
    (TableComparisonPlots.PCA_JUXTAPOSITION, PCAJuxtapositionPlot),
    (TableComparisonPlots.TRUNCATED_SVD_JUXTAPOSITION, TruncatedSVDJuxtapositionPlot),
    (TableComparisonPlots.TSNE_JUXTAPOSITION, TSNEJuxtapositionPlot),
]

SCORE_COLLECTION_TEST_CASES = [
    (TableComparisonScoreCollections.JS_DISTANCE, JSDistanceScores, {"a": 0.1, "b": 0.2}),
]

ARRAY_COLLECTION_TEST_CASES = [
    (TableComparisonArrayCollections.MEAN_JUXTAPOSITION, MeanJuxtapositionArrays),
    (TableComparisonArrayCollections.STD_JUXTAPOSITION, STDJuxtapositionArrays),
    (TableComparisonArrayCollections.VARIANCE_JUXTAPOSITION, VarianceJuxtapositionArrays),
    (TableComparisonArrayCollections.MEDIAN_JUXTAPOSITION, MedianJuxtapositionArrays),
    (
        TableComparisonArrayCollections.FIRST_QUARTILE_JUXTAPOSITION,
        FirstQuartileJuxtapositionArrays,
    ),
    (
        TableComparisonArrayCollections.THIRD_QUARTILE_JUXTAPOSITION,
        ThirdQuartileJuxtapositionArrays,
    ),
    (TableComparisonArrayCollections.MIN_JUXTAPOSITION, MinJuxtapositionArrays),
    (TableComparisonArrayCollections.MAX_JUXTAPOSITION, MaxJuxtapositionArrays),
]

PLOT_COLLECTION_TEST_CASES = [
    (TableComparisonPlotCollections.PDF, PDFPlots),
    (TableComparisonPlotCollections.CDF, CDFPlots),
    (TableComparisonPlotCollections.CORRELATION_HEATMAPS, CorrelationHeatmaps),
]


@pytest.mark.parametrize("artifact_type, artifact_class, fake_result", SCORE_TEST_CASES)
def test_produce_score(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    artifact_type: TableComparisonScoreType[Any],
    artifact_class: type[TableComparisonArtifact[Any, Any]],
    fake_result: Any,
) -> None:
    engine = TableComparisonEngine.build(resource_spec=resource_spec)
    resources = DatasetComparisonArtifactResources(
        dataset_real=df_real, dataset_synthetic=df_synthetic
    )
    spy_get = mocker.spy(obj=TableComparisonScoreRegistry, name="get")
    spy_compute = mocker.patch.object(
        target=artifact_class, attribute="compute", return_value=fake_result
    )
    result = engine.produce_score(score_type=artifact_type, resources=resources)
    spy_get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    spy_compute.assert_called_once_with(resources=resources)
    assert result == fake_result


@pytest.mark.parametrize("artifact_type, artifact_class, fake_result", SCORE_TEST_CASES)
def test_produce_dataset_comparison_score(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    artifact_type: TableComparisonScoreType[Any],
    artifact_class: type[TableComparisonArtifact[Any, Any]],
    fake_result: Any,
) -> None:
    engine = TableComparisonEngine.build(resource_spec=resource_spec)
    spy_get = mocker.spy(obj=TableComparisonScoreRegistry, name="get")
    spy_compute = mocker.patch.object(
        target=artifact_class, attribute="compute", return_value=fake_result
    )
    result = engine.produce_dataset_comparison_score(
        score_type=artifact_type,
        dataset_real=df_real,
        dataset_synthetic=df_synthetic,
    )
    spy_get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    spy_compute.assert_called_once_with(resources=mocker.ANY)
    assert result == fake_result


@pytest.fixture
def fake_array() -> np.ndarray:
    return np.array([[1, 2], [3, 4]])


@pytest.fixture
def register_custom_array(mocker: MockerFixture):
    registry: Any = TableComparisonArrayRegistry
    mocker.patch.dict(in_dict=registry._artifact_repository)
    TableComparisonArrayRegistry.register_artifact(artifact_type=CustomArrays.CUSTOM_ARRAY)(
        CustomArray
    )


@pytest.mark.usefixtures("register_custom_array")
@pytest.mark.parametrize("artifact_type, artifact_class, fake_result", ARRAY_TEST_CASES)
def test_produce_array(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    artifact_type: TableComparisonArrayType[Any],
    artifact_class: type[TableComparisonArtifact[Any, Any]],
    fake_result: Any,
) -> None:
    engine = TableComparisonEngine.build(resource_spec=resource_spec)
    resources = DatasetComparisonArtifactResources(
        dataset_real=df_real, dataset_synthetic=df_synthetic
    )
    spy_get = mocker.spy(obj=TableComparisonArrayRegistry, name="get")
    spy_compute = mocker.patch.object(
        target=artifact_class, attribute="compute", return_value=fake_result
    )
    result = engine.produce_array(array_type=artifact_type, resources=resources)
    spy_get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    spy_compute.assert_called_once_with(resources=resources)
    np.testing.assert_array_equal(result, fake_result)


@pytest.mark.usefixtures("register_custom_array")
@pytest.mark.parametrize("artifact_type, artifact_class, fake_result", ARRAY_TEST_CASES)
def test_produce_dataset_comparison_array(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    artifact_type: TableComparisonArrayType[Any],
    artifact_class: type[TableComparisonArtifact[Any, Any]],
    fake_result: Any,
) -> None:
    engine = TableComparisonEngine.build(resource_spec=resource_spec)
    spy_get = mocker.spy(obj=TableComparisonArrayRegistry, name="get")
    spy_compute = mocker.patch.object(
        target=artifact_class, attribute="compute", return_value=fake_result
    )
    result = engine.produce_dataset_comparison_array(
        array_type=artifact_type,
        dataset_real=df_real,
        dataset_synthetic=df_synthetic,
    )
    spy_get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    spy_compute.assert_called_once_with(resources=mocker.ANY)
    np.testing.assert_array_equal(result, fake_result)


@pytest.fixture
def fake_figure(mocker: MockerFixture) -> Figure:
    return mocker.MagicMock(spec=Figure)


@pytest.mark.parametrize("artifact_type, artifact_class", PLOT_TEST_CASES)
def test_produce_plot(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    fake_figure: Figure,
    artifact_type: TableComparisonPlotType[Any],
    artifact_class: type[TableComparisonArtifact[Any, Any]],
) -> None:
    engine = TableComparisonEngine.build(resource_spec=resource_spec)
    resources = DatasetComparisonArtifactResources(
        dataset_real=df_real, dataset_synthetic=df_synthetic
    )
    spy_get = mocker.spy(obj=TableComparisonPlotRegistry, name="get")
    spy_compute = mocker.patch.object(
        target=artifact_class, attribute="compute", return_value=fake_figure
    )
    result = engine.produce_plot(plot_type=artifact_type, resources=resources)
    spy_get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    spy_compute.assert_called_once_with(resources=resources)
    assert result is fake_figure


@pytest.mark.parametrize("artifact_type, artifact_class", PLOT_TEST_CASES)
def test_produce_dataset_comparison_plot(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    fake_figure: Figure,
    artifact_type: TableComparisonPlotType[Any],
    artifact_class: type[TableComparisonArtifact[Any, Any]],
) -> None:
    engine = TableComparisonEngine.build(resource_spec=resource_spec)
    spy_get = mocker.spy(obj=TableComparisonPlotRegistry, name="get")
    spy_compute = mocker.patch.object(
        target=artifact_class, attribute="compute", return_value=fake_figure
    )
    result = engine.produce_dataset_comparison_plot(
        plot_type=artifact_type,
        dataset_real=df_real,
        dataset_synthetic=df_synthetic,
    )
    spy_get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    spy_compute.assert_called_once_with(resources=mocker.ANY)
    assert result is fake_figure


@pytest.mark.parametrize("artifact_type, artifact_class, fake_result", SCORE_COLLECTION_TEST_CASES)
def test_produce_score_collection(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    artifact_type: TableComparisonScoreCollectionType[Any],
    artifact_class: type[TableComparisonArtifact[Any, Any]],
    fake_result: dict[str, float],
) -> None:
    engine = TableComparisonEngine.build(resource_spec=resource_spec)
    resources = DatasetComparisonArtifactResources(
        dataset_real=df_real, dataset_synthetic=df_synthetic
    )

    spy_get = mocker.spy(obj=TableComparisonScoreCollectionRegistry, name="get")
    spy_compute = mocker.patch.object(
        target=artifact_class, attribute="compute", return_value=fake_result
    )
    result = engine.produce_score_collection(
        score_collection_type=artifact_type, resources=resources
    )
    spy_get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    spy_compute.assert_called_once_with(resources=resources)
    assert result == fake_result


@pytest.mark.parametrize("artifact_type, artifact_class, fake_result", SCORE_COLLECTION_TEST_CASES)
def test_produce_dataset_comparison_score_collection(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    artifact_type: TableComparisonScoreCollectionType[Any],
    artifact_class: type[TableComparisonArtifact[Any, Any]],
    fake_result: dict[str, float],
) -> None:
    engine = TableComparisonEngine.build(resource_spec=resource_spec)

    spy_get = mocker.spy(obj=TableComparisonScoreCollectionRegistry, name="get")
    spy_compute = mocker.patch.object(
        target=artifact_class, attribute="compute", return_value=fake_result
    )
    result = engine.produce_dataset_comparison_score_collection(
        score_collection_type=artifact_type,
        dataset_real=df_real,
        dataset_synthetic=df_synthetic,
    )
    spy_get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    spy_compute.assert_called_once_with(resources=mocker.ANY)
    assert result == fake_result


@pytest.fixture
def fake_array_collection() -> dict[str, np.ndarray]:
    return {"real": np.array([1.0, 2.0]), "synthetic": np.array([1.5, 2.5])}


@pytest.mark.parametrize("artifact_type, artifact_class", ARRAY_COLLECTION_TEST_CASES)
def test_produce_array_collection(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    fake_array_collection: dict[str, np.ndarray],
    artifact_type: TableComparisonArrayCollectionType[Any],
    artifact_class: type[TableComparisonArtifact[Any, Any]],
) -> None:
    engine = TableComparisonEngine.build(resource_spec=resource_spec)
    resources = DatasetComparisonArtifactResources(
        dataset_real=df_real, dataset_synthetic=df_synthetic
    )

    spy_get = mocker.spy(obj=TableComparisonArrayCollectionRegistry, name="get")
    spy_compute = mocker.patch.object(
        target=artifact_class, attribute="compute", return_value=fake_array_collection
    )
    result = engine.produce_array_collection(
        array_collection_type=artifact_type, resources=resources
    )
    spy_get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    spy_compute.assert_called_once_with(resources=resources)
    for key in fake_array_collection:
        np.testing.assert_array_equal(result[key], fake_array_collection[key])


@pytest.mark.parametrize("artifact_type, artifact_class", ARRAY_COLLECTION_TEST_CASES)
def test_produce_dataset_comparison_array_collection(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    fake_array_collection: dict[str, np.ndarray],
    artifact_type: TableComparisonArrayCollectionType[Any],
    artifact_class: type[TableComparisonArtifact[Any, Any]],
) -> None:
    engine = TableComparisonEngine.build(resource_spec=resource_spec)

    spy_get = mocker.spy(obj=TableComparisonArrayCollectionRegistry, name="get")
    spy_compute = mocker.patch.object(
        target=artifact_class, attribute="compute", return_value=fake_array_collection
    )

    result = engine.produce_dataset_comparison_array_collection(
        array_collection_type=artifact_type,
        dataset_real=df_real,
        dataset_synthetic=df_synthetic,
    )

    spy_get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    spy_compute.assert_called_once_with(resources=mocker.ANY)
    for key in fake_array_collection:
        np.testing.assert_array_equal(result[key], fake_array_collection[key])


@pytest.fixture
def fake_plot_collection(mocker: MockerFixture) -> dict[str, Figure]:
    return {"plot_1": mocker.MagicMock(spec=Figure), "plot_2": mocker.MagicMock(spec=Figure)}


@pytest.mark.parametrize("artifact_type, artifact_class", PLOT_COLLECTION_TEST_CASES)
def test_produce_plot_collection(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    fake_plot_collection: dict[str, Figure],
    artifact_type: TableComparisonPlotCollectionType[Any],
    artifact_class: type[TableComparisonArtifact[Any, Any]],
) -> None:
    engine = TableComparisonEngine.build(resource_spec=resource_spec)
    resources = DatasetComparisonArtifactResources(
        dataset_real=df_real, dataset_synthetic=df_synthetic
    )
    spy_get = mocker.spy(obj=TableComparisonPlotCollectionRegistry, name="get")
    spy_compute = mocker.patch.object(
        target=artifact_class, attribute="compute", return_value=fake_plot_collection
    )
    result = engine.produce_plot_collection(plot_collection_type=artifact_type, resources=resources)
    spy_get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    spy_compute.assert_called_once_with(resources=resources)
    assert result == fake_plot_collection


@pytest.mark.parametrize("artifact_type, artifact_class", PLOT_COLLECTION_TEST_CASES)
def test_produce_dataset_comparison_plot_collection(
    mocker: MockerFixture,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    fake_plot_collection: dict[str, Figure],
    artifact_type: TableComparisonPlotCollectionType[Any],
    artifact_class: type[TableComparisonArtifact[Any, Any]],
) -> None:
    engine = TableComparisonEngine.build(resource_spec=resource_spec)
    spy_get = mocker.spy(obj=TableComparisonPlotCollectionRegistry, name="get")
    spy_compute = mocker.patch.object(
        target=artifact_class, attribute="compute", return_value=fake_plot_collection
    )
    result = engine.produce_dataset_comparison_plot_collection(
        plot_collection_type=artifact_type,
        dataset_real=df_real,
        dataset_synthetic=df_synthetic,
    )
    spy_get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
    spy_compute.assert_called_once_with(resources=mocker.ANY)
    assert result == fake_plot_collection
