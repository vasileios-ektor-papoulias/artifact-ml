import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.table_comparison.projections.base.plotter import (
    ProjectionPlotter,
    ProjectionPlotterConfig,
)
from artifact_core._libs.tools.plotters.plot_combiner import PlotCombiner
from matplotlib.figure import Figure
from pytest_mock import MockerFixture


@pytest.mark.parametrize(
    "projection_2d_real_dispatcher, projection_plotter_dispatcher, projection_name, "
    + "expected_title_contains, expected_axis_labels, expect_has_collections, expected_figsize",
    [
        (
            "projection_2d_real",
            "default_projection_plotter",
            "PCA",
            "2D Projection: PCA",
            {"x": "Dim 1", "y": "Dim 2"},
            True,
            None,
        ),
        (
            "null",
            "default_projection_plotter",
            "PCA",
            "",
            {},
            False,
            None,
        ),
        (
            "projection_2d_real",
            "custom_projection_plotter",
            "PCA",
            "Custom Projection: PCA",
            {"x": "Dim 1", "y": "Dim 2"},
            True,
            (8, 8),
        ),
    ],
    indirect=["projection_2d_real_dispatcher", "projection_plotter_dispatcher"],
)
def test_produce_projection_plot(
    set_agg_backend,
    close_all_figs_after_test,
    projection_2d_real_dispatcher: Array | None,
    projection_plotter_dispatcher: ProjectionPlotter,
    projection_name: str,
    expected_title_contains: str,
    expected_axis_labels: dict[str, str],
    expect_has_collections: bool,
    expected_figsize: tuple[float, float] | None,
) -> None:
    projection_data = projection_2d_real_dispatcher
    plotter = projection_plotter_dispatcher
    result = plotter.produce_projection_plot(
        dataset_projection_2d=projection_data,
        projection_name=projection_name,
    )
    assert isinstance(result, Figure), "Result should be a Figure"
    assert result.get_axes(), "Figure should have at least one axis"
    ax = result.axes[0]
    if projection_data is None:
        ax_title = ax.get_title()
        expected_title = f"{projection_name}: Projection failed (rank or numeric issues)."
        assert ax_title == expected_title, f"Expected title '{expected_title}', got '{ax_title}'"
        assert not ax.axison, "Axis should be turned off for None projection"
    else:
        assert len(result.texts) >= 1, "Figure should have at least one text element (title)"
        title_text = result.texts[0].get_text() if result.texts else ""
        if expected_title_contains:
            assert expected_title_contains in title_text, (
                f"Expected title to contain '{expected_title_contains}', got '{title_text}'"
            )
        if expected_axis_labels:
            assert ax.get_xlabel() == expected_axis_labels["x"], (
                f"Expected x-label '{expected_axis_labels['x']}', got '{ax.get_xlabel()}'"
            )
            assert ax.get_ylabel() == expected_axis_labels["y"], (
                f"Expected y-label '{expected_axis_labels['y']}', got '{ax.get_ylabel()}'"
            )
        if expect_has_collections:
            assert len(ax.collections) > 0, "Axis should have collections (scatter)"
        if expected_figsize:
            width, height = result.get_size_inches()
            assert (width, height) == expected_figsize, (
                f"Expected figure size {expected_figsize}, got ({width}, {height})"
            )


@pytest.mark.parametrize(
    "projection_2d_real_dispatcher, projection_2d_synthetic_dispatcher, "
    + "projection_plotter_dispatcher, projection_name, "
    + "expected_title, expected_axes_count, expected_dpi",
    [
        (
            "projection_2d_real",
            "projection_2d_synthetic",
            "default_projection_plotter",
            "PCA",
            "2D Projection Comparison: PCA",
            2,
            None,
        ),
        (
            "projection_2d_real",
            "null",
            "default_projection_plotter",
            "PCA",
            "2D Projection Comparison: PCA",
            2,
            None,
        ),
        (
            "projection_2d_real",
            "projection_2d_synthetic",
            "custom_projection_plotter",
            "PCA",
            "Custom Combined Title: PCA",
            2,
            100,
        ),
    ],
    indirect=[
        "projection_2d_real_dispatcher",
        "projection_2d_synthetic_dispatcher",
        "projection_plotter_dispatcher",
    ],
)
def test_produce_projection_comparison_plot(
    set_agg_backend,
    close_all_figs_after_test,
    projection_2d_real_dispatcher: Array | None,
    projection_2d_synthetic_dispatcher: Array | None,
    projection_plotter_dispatcher: ProjectionPlotter,
    projection_name: str,
    expected_title: str,
    expected_axes_count: int,
    expected_dpi: float | None,
) -> None:
    real_projection_data = projection_2d_real_dispatcher
    synthetic_projection_data = projection_2d_synthetic_dispatcher
    plotter = projection_plotter_dispatcher
    result = plotter.produce_projection_comparison_plot(
        dataset_projection_2d_real=real_projection_data,
        dataset_projection_2d_synthetic=synthetic_projection_data,
        projection_name=projection_name,
    )
    assert isinstance(result, Figure), "Result should be a Figure"
    assert result.get_axes(), "Figure should have at least one axis"
    assert len(result.texts) >= 1, "Figure should have at least one text element (title)"
    title_text = result.texts[0].get_text() if result.texts else ""
    assert expected_title in title_text, (
        f"Expected title to contain '{expected_title}', got '{title_text}'"
    )
    assert len(result.axes) == expected_axes_count, (
        f"Expected {expected_axes_count} axes, got {len(result.axes)}"
    )
    for i, ax in enumerate(result.axes):
        assert ax is not None, f"Subplot {i} should exist"
    if expected_dpi:
        assert result.dpi == expected_dpi, f"Expected DPI {expected_dpi}, got {result.dpi}"


@pytest.mark.parametrize(
    "config, expected_labels",
    [
        (ProjectionPlotterConfig(), ["Real", "Synthetic"]),
        (
            ProjectionPlotterConfig(
                combined_plot_real_key="Train", combined_plot_synthetic_key="Generated"
            ),
            ["Train", "Generated"],
        ),
    ],
)
def test_produce_projection_comparison_plot_labels(
    set_agg_backend,
    close_all_figs_after_test,
    config: ProjectionPlotterConfig,
    expected_labels: list[str],
) -> None:
    projection = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = ProjectionPlotter(config=config).produce_projection_comparison_plot(
        dataset_projection_2d_real=projection,
        dataset_projection_2d_synthetic=projection,
        projection_name="PCA",
    )
    assert [ax.get_title() for ax in result.axes] == expected_labels


def test_produce_projection_plot_raises_on_wrong_shape() -> None:
    plotter = ProjectionPlotter(config=ProjectionPlotterConfig())
    with pytest.raises(ValueError, match="Expected shape"):
        plotter.produce_projection_plot(
            dataset_projection_2d=np.zeros((5, 3)), projection_name="Dummy"
        )


def test_produce_projection_comparison_plot_shares_axis_limits(
    mocker: MockerFixture, set_agg_backend, close_all_figs_after_test
) -> None:
    spy_combine = mocker.spy(obj=PlotCombiner, name="combine")
    projection_real = np.array([[0.0, 0.0], [1.0, 1.0]])
    projection_synthetic = projection_real + 50.0
    ProjectionPlotter().produce_projection_comparison_plot(
        dataset_projection_2d_real=projection_real,
        dataset_projection_2d_synthetic=projection_synthetic,
        projection_name="PCA",
    )
    ax_real, ax_synthetic = (fig.axes[0] for fig in spy_combine.call_args.kwargs["plots"].values())
    assert ax_real.get_xlim() == ax_synthetic.get_xlim()
    assert ax_real.get_ylim() == ax_synthetic.get_ylim()
    assert ax_real.get_xlim()[0] <= 0.0
    assert ax_real.get_xlim()[1] >= 51.0
