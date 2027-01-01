from typing import Any

import pandas as pd
import pytest
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol
from artifact_core.table_comparison import (
    TableComparisonEngine,
    TableComparisonPlotType,
    TableComparisonScoreCollectionType,
    TableComparisonScoreType,
)
from artifact_core.table_comparison.hyperparams import (
    CategoricalAssociationType,
    ContinuousAssociationType,
    CorrelationDistanceScoreHyperparams,
    CorrelationHeatmapJuxtapositionPlotHyperparams,
    JSDistanceScoresHyperparams,
    MeanJSDistanceScoreHyperparams,
    VectorDistanceMetric,
)
from matplotlib.figure import Figure

from tests._support.table_comparison.data import (
    build_df_real,
    build_df_synthetic,
    build_resource_spec,
)


@pytest.fixture
def resource_spec() -> TabularDataSpecProtocol:
    return build_resource_spec()


@pytest.fixture
def df_real() -> pd.DataFrame:
    return build_df_real()


@pytest.fixture
def df_synthetic() -> pd.DataFrame:
    return build_df_synthetic()


@pytest.mark.parametrize(
    "score_type", [TableComparisonScoreType.MEAN_JS_DISTANCE, "MEAN_JS_DISTANCE"]
)
def test_produce_dataset_comparison_score_with_hyperparams(
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    score_type: TableComparisonScoreType | str,
) -> None:
    engine = TableComparisonEngine.build(resource_spec=resource_spec)

    def produce(**kwargs: Any) -> float:
        return engine.produce_dataset_comparison_score(
            score_type=score_type, dataset_real=df_real, dataset_synthetic=df_synthetic, **kwargs
        )

    configured = produce()
    by_instance = produce(
        hyperparams=MeanJSDistanceScoreHyperparams(n_bins_cts_histogram=2, categorical_only=False)
    )
    by_mapping = produce(hyperparams={"n_bins_cts_histogram": 2, "categorical_only": False})
    assert by_instance == by_mapping
    assert by_instance != configured
    assert produce() == configured


def test_hyperparams_of_scores_and_score_collections_agree(
    resource_spec: TabularDataSpecProtocol, df_real: pd.DataFrame, df_synthetic: pd.DataFrame
) -> None:
    engine = TableComparisonEngine.build(resource_spec=resource_spec)
    datasets: dict[str, pd.DataFrame] = {"dataset_real": df_real, "dataset_synthetic": df_synthetic}
    distances = engine.produce_dataset_comparison_score_collection(
        score_collection_type=TableComparisonScoreCollectionType.JS_DISTANCE,
        **datasets,
        hyperparams=JSDistanceScoresHyperparams(n_bins_cts_histogram=2, categorical_only=True),
    )
    mean_distance = engine.produce_dataset_comparison_score(
        score_type=TableComparisonScoreType.MEAN_JS_DISTANCE,
        **datasets,
        hyperparams=MeanJSDistanceScoreHyperparams(n_bins_cts_histogram=2, categorical_only=True),
    )
    assert set(distances) == set(resource_spec.cat_features)
    assert mean_distance == pytest.approx(sum(distances.values()) / len(distances))


def test_hyperparams_take_enums(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
) -> None:
    engine = TableComparisonEngine.build(resource_spec=resource_spec)
    score = engine.produce_dataset_comparison_score(
        score_type=TableComparisonScoreType.CORRELATION_DISTANCE,
        dataset_real=df_real,
        dataset_synthetic=df_synthetic,
        hyperparams=CorrelationDistanceScoreHyperparams(
            categorical_association_type=CategoricalAssociationType.CRAMERS_V,
            continuous_association_type=ContinuousAssociationType.KENDALL,
            vector_distance_metric=VectorDistanceMetric.L2,
        ),
    )
    plot = engine.produce_dataset_comparison_plot(
        plot_type=TableComparisonPlotType.CORRELATION_HEATMAP_JUXTAPOSITION,
        dataset_real=df_real,
        dataset_synthetic=df_synthetic,
        hyperparams=CorrelationHeatmapJuxtapositionPlotHyperparams(
            categorical_association_type=CategoricalAssociationType.CRAMERS_V,
            continuous_association_type=ContinuousAssociationType.KENDALL,
        ),
    )
    assert isinstance(score, float)
    assert isinstance(plot, Figure)


@pytest.mark.parametrize(
    "score_type", [TableComparisonScoreType.CORRELATION_DISTANCE, "CORRELATION_DISTANCE"]
)
def test_hyperparams_of_another_artifact(
    resource_spec: TabularDataSpecProtocol,
    df_real: pd.DataFrame,
    df_synthetic: pd.DataFrame,
    score_type: TableComparisonScoreType | str,
) -> None:
    engine = TableComparisonEngine.build(resource_spec=resource_spec)
    kwargs: dict[str, Any] = {
        "hyperparams": MeanJSDistanceScoreHyperparams(
            n_bins_cts_histogram=2, categorical_only=False
        )
    }
    with pytest.raises(TypeError, match="Artifact CORRELATION_DISTANCE takes hyperparams of type"):
        engine.produce_dataset_comparison_score(
            score_type=score_type, dataset_real=df_real, dataset_synthetic=df_synthetic, **kwargs
        )
