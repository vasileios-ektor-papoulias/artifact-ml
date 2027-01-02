import numpy as np
import pandas as pd
import pytest
from artifact_core._libs.artifacts.table_comparison.correlations.calculator import (
    CategoricalAssociationType,
    ContinuousAssociationType,
    CorrelationCalculator,
)
from artifact_core._libs.artifacts.table_comparison.correlations.heatmap_plotter import (
    CorrelationHeatmapPlotter,
)
from artifact_core._libs.tools.plotters.plot_combiner import PlotCombinationConfig
from matplotlib.figure import Figure
from pytest_mock import MockerFixture


@pytest.mark.parametrize(
    "df_pair_dispatcher, cat_features, cat_corr_type, cont_corr_type, expected_subplot_titles",
    [
        (
            ("df_small_real", "df_small_synthetic"),
            ["cat_1", "cat_2"],
            CategoricalAssociationType.CRAMERS_V,
            ContinuousAssociationType.PEARSON,
            ["Real", "Synthetic", "Absolute Difference"],
        ),
        (
            ("df_small_real", "df_small_synthetic"),
            ["cat_1", "cat_2"],
            CategoricalAssociationType.THEILS_U,
            ContinuousAssociationType.SPEARMAN,
            ["Real", "Synthetic", "Absolute Difference"],
        ),
    ],
    indirect=["df_pair_dispatcher"],
)
def test_get_combined_correlation_plot(
    set_agg_backend,
    close_all_figs_after_test,
    df_pair_dispatcher: tuple[pd.DataFrame, pd.DataFrame],
    cat_features: list[str],
    cat_corr_type: CategoricalAssociationType,
    cont_corr_type: ContinuousAssociationType,
    expected_subplot_titles: list[str],
) -> None:
    df_real, df_synthetic = df_pair_dispatcher
    result = CorrelationHeatmapPlotter.get_combined_correlation_heatmaps(
        categorical_correlation_type=cat_corr_type,
        continuous_correlation_type=cont_corr_type,
        dataset_real=df_real,
        dataset_synthetic=df_synthetic,
        cat_features=cat_features,
    )
    assert isinstance(result, Figure), "Result should be a Figure"
    assert result.get_axes(), "Figure should have at least one axis"
    assert len(result.texts) >= 1, "Figure should have at least one text element (title)"
    title_text = result.texts[0].get_text() if result.texts else ""
    assert "Pairwise Correlation Heatmaps" in title_text, (
        f"Expected title to contain 'Pairwise Correlation Heatmaps', got '{title_text}'"
    )
    expected_axes_count = 3
    assert len(result.axes) == expected_axes_count, (
        f"Expected {expected_axes_count} axes, got {len(result.axes)}"
    )
    for i, (ax, expected_title) in enumerate(zip(result.axes, expected_subplot_titles)):
        title = ax.get_title()
        assert title is not None, f"Subplot {i} should have a title"
        assert ax.get_xticklabels(), f"Subplot {i} should have x tick labels"
        assert ax.get_yticklabels(), f"Subplot {i} should have y tick labels"
        assert ax.get_window_extent().width > 0, f"Subplot {i} width should be positive"
        assert ax.get_window_extent().height > 0, f"Subplot {i} height should be positive"


@pytest.mark.parametrize(
    "df_pair_dispatcher, cat_features, custom_config",
    [
        (
            ("df_small_real", "df_small_synthetic"),
            ["cat_1", "cat_2"],
            PlotCombinationConfig(
                n_cols=2,
                dpi=100,
                figsize_horizontal_multiplier=4,
                figsize_vertical_multiplier=4,
                combined_title="Custom Combined Title",
            ),
        ),
    ],
    indirect=["df_pair_dispatcher"],
)
def test_get_combined_correlation_plot_with_custom_config(
    set_agg_backend,
    close_all_figs_after_test,
    df_pair_dispatcher: tuple[pd.DataFrame, pd.DataFrame],
    cat_features: list[str],
    custom_config: PlotCombinationConfig,
) -> None:
    df_real, df_synthetic = df_pair_dispatcher
    result = CorrelationHeatmapPlotter.get_combined_correlation_heatmaps(
        categorical_correlation_type=CategoricalAssociationType.CRAMERS_V,
        continuous_correlation_type=ContinuousAssociationType.PEARSON,
        dataset_real=df_real,
        dataset_synthetic=df_synthetic,
        cat_features=cat_features,
        plot_combiner_config=custom_config,
    )

    assert isinstance(result, Figure), "Result should be a Figure"
    assert len(result.texts) >= 1, "Figure should have at least one text element (title)"
    title_text = result.texts[0].get_text() if result.texts else ""
    expected_title = (
        custom_config.combined_title if custom_config.combined_title is not None else ""
    )
    assert expected_title in title_text, (
        f"Expected title to contain '{custom_config.combined_title}', got '{title_text}'"
    )
    assert result.dpi == custom_config.dpi, f"Expected DPI {custom_config.dpi}, got {result.dpi}"


def test_get_correlation_heatmap_collection(
    mocker: MockerFixture, df_small_real: pd.DataFrame, df_small_synthetic: pd.DataFrame
) -> None:
    spy_calculator = mocker.spy(obj=CorrelationCalculator, name="compute_df_collection")
    plots = CorrelationHeatmapPlotter.get_correlation_heatmap_collection(
        categorical_correlation_type=CategoricalAssociationType.CRAMERS_V,
        continuous_correlation_type=ContinuousAssociationType.PEARSON,
        dataset_real=df_small_real,
        dataset_synthetic=df_small_synthetic,
        cat_features=["cat_1", "cat_2"],
    )
    assert list(plots) == ["Real", "Synthetic", "Absolute Difference"]
    assert [plot.texts[0].get_text() for plot in plots.values()] == [
        "Pairwise Correlations",
        "Pairwise Correlations",
        "Pairwise Correlation Absolute Differences",
    ]
    assert {plot.axes[0].get_title() for plot in plots.values()} == {
        "Categorical: CRAMERS_V|Continuous: PEARSON"
    }
    for panel, plot in plots.items():
        drawn = np.asarray(plot.axes[0].collections[0].get_array())
        np.testing.assert_allclose(drawn, spy_calculator.spy_return[panel])


def test_heatmap_of_features_with_dollar_signs(
    set_agg_backend: None, close_all_figs_after_test: None
) -> None:
    dataset = pd.DataFrame({r"$\price$": [1.0, 2.0, 4.0], "$10-$20": [3.0, 1.0, 2.0]})
    plots = CorrelationHeatmapPlotter.get_correlation_heatmap_collection(
        categorical_correlation_type=CategoricalAssociationType.CRAMERS_V,
        continuous_correlation_type=ContinuousAssociationType.PEARSON,
        dataset_real=dataset,
        dataset_synthetic=dataset,
        cat_features=[],
    )
    for fig in plots.values():
        fig.canvas.draw()
        labels = [label.get_text() for label in fig.axes[0].get_xticklabels()]
        assert labels == [r"\$\price\$ (con)", r"\$10-\$20 (con)"]
