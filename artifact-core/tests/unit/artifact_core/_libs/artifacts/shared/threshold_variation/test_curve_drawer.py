import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.shared.threshold_variation.curve_drawer import (
    CurveConfig,
    CurveDrawer,
    CurveLabels,
)


@pytest.fixture
def arr_points() -> Array:
    return np.array([[0.1, 0.3, 0.9], [0.2, 0.7, 0.4]])


@pytest.fixture
def labels() -> CurveLabels:
    return CurveLabels(
        curve="Curve", title="Title", x_axis="x", y_axis="y", legend_location="lower right"
    )


@pytest.mark.parametrize("show_baseline, expected_n_lines", [(True, 2), (False, 1)])
def test_draw_with_diagonal(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    arr_points: Array,
    labels: CurveLabels,
    show_baseline: bool,
    expected_n_lines: int,
) -> None:
    result = CurveDrawer.draw_with_diagonal(
        arr_points=arr_points,
        labels=labels,
        config=CurveConfig(show_baseline=show_baseline),
        diagonal=((0, 1), (1, 0)),
    )
    ax = result.axes[0]
    assert (ax.get_title(), ax.get_xlabel(), ax.get_ylabel()) == ("Title", "x", "y")
    assert len(ax.lines) == expected_n_lines
    expected_lines = [arr_points[:, :2], np.array([[0, 1], [1, 0]])]
    for line, expected in zip(ax.lines, expected_lines):
        np.testing.assert_allclose(np.asarray(line.get_xydata(), dtype=float), expected)


@pytest.mark.parametrize(
    "show_baseline, expected_labels", [(True, ["Curve", "Baseline (π=0.25)"]), (False, ["Curve"])]
)
def test_draw_with_level(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    arr_points: Array,
    labels: CurveLabels,
    show_baseline: bool,
    expected_labels: list[str],
) -> None:
    result = CurveDrawer.draw_with_level(
        arr_points=arr_points,
        labels=labels,
        config=CurveConfig(show_baseline=show_baseline),
        level=0.25,
    )
    ax = result.axes[0]
    (curve,) = ax.lines
    np.testing.assert_allclose(np.asarray(curve.get_xydata(), dtype=float), arr_points[:, :2])
    legend = ax.get_legend()
    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == expected_labels


def test_draw_note(set_agg_backend: None, close_all_figs_after_test: None) -> None:
    result = CurveDrawer.draw_note(note="Needs both classes", config=CurveConfig())
    ax = result.axes[0]
    assert len(ax.lines) == 0
    assert [text.get_text() for text in ax.texts] == ["Needs both classes"]


def test_draw_shows_dollar_signs(
    set_agg_backend: None, close_all_figs_after_test: None, arr_points: Array, labels: CurveLabels
) -> None:
    curve = CurveDrawer.draw_with_diagonal(
        arr_points=arr_points, labels=labels, config=CurveConfig(), diagonal=((0, 0), (1, 1))
    )
    note = CurveDrawer.draw_note(note="$10-$20", config=CurveConfig())
    assert not curve.axes[0].title.get_parse_math()
    assert not note.axes[0].texts[0].get_parse_math()
