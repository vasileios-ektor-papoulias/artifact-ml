import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.shared.confusion.normalizer import (
    ConfusionMatrixNormalizationStrategy,
)
from artifact_core._libs.artifacts.shared.confusion.plotter import (
    ConfusionMatrixPlotConfig,
    ConfusionMatrixPlotter,
)
from matplotlib.backends.backend_agg import FigureCanvasAgg


@pytest.mark.parametrize(
    "arr_cm, class_names, normalization, expected_values",
    [
        (
            np.array([[3, 1], [0, 5]]),
            ["A", "B"],
            ConfusionMatrixNormalizationStrategy.NONE,
            ["3", "1", "0", "5"],
        ),
        (
            np.array([[0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [0.25, 0.25, 0.5]]),
            ["A", "B", "C"],
            ConfusionMatrixNormalizationStrategy.TRUE,
            ["0.50", "0.50", "0.00", "0.00", "1.00", "0.00", "0.25", "0.25", "0.50"],
        ),
    ],
)
def test_plot(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    arr_cm: Array,
    class_names: list[str],
    normalization: ConfusionMatrixNormalizationStrategy,
    expected_values: list[str],
) -> None:
    result = ConfusionMatrixPlotter.plot(
        arr_cm=arr_cm, class_names=class_names, normalization=normalization
    )
    ax = result.axes[0]
    assert ax.get_title() == "Confusion Matrix"
    assert [label.get_text() for label in ax.get_xticklabels()] == class_names
    assert [label.get_text() for label in ax.get_yticklabels()] == class_names
    assert [text.get_text() for text in ax.texts] == expected_values
    drawn = np.asarray(ax.images[0].get_array())
    np.testing.assert_allclose(abs(drawn), arr_cm)
    off_diagonal = ~np.eye(N=len(arr_cm), dtype=bool)
    assert (np.diag(drawn) >= 0).all()
    assert (drawn[off_diagonal] <= 0).all()


def test_plot_with_custom_config(set_agg_backend: None, close_all_figs_after_test: None) -> None:
    result = ConfusionMatrixPlotter.plot(
        arr_cm=np.array([[3, 1], [0, 5]]),
        class_names=["A", "B"],
        normalization=ConfusionMatrixNormalizationStrategy.NONE,
        config=ConfusionMatrixPlotConfig(title="Custom Title", dpi=100, show_values=False),
    )
    assert result.dpi == 100
    assert result.axes[0].get_title() == "Custom Title"
    assert len(result.axes[0].texts) == 0


@pytest.mark.parametrize("n_classes", [2, 4])
def test_plot_without_items(
    set_agg_backend: None, close_all_figs_after_test: None, n_classes: int
) -> None:
    result = ConfusionMatrixPlotter.plot(
        arr_cm=np.zeros(shape=(n_classes, n_classes)),
        class_names=[str(number) for number in range(n_classes)],
        normalization=ConfusionMatrixNormalizationStrategy.NONE,
    )
    assert result.axes[0].images[0].get_clim() == (-1.0, 1.0)


@pytest.mark.parametrize(
    "class_names",
    [
        ["a class with a long name", "another class with a long name"],
        ["a", "$10-$20", "a class with a long name of many characters"],
    ],
)
def test_plot_with_long_class_names(
    set_agg_backend: None, close_all_figs_after_test: None, class_names: list[str]
) -> None:
    n_classes = len(class_names)
    result = ConfusionMatrixPlotter.plot(
        arr_cm=np.eye(N=n_classes),
        class_names=class_names,
        normalization=ConfusionMatrixNormalizationStrategy.NONE,
    )
    FigureCanvasAgg(figure=result).draw()
    ax = result.axes[0]
    right_ends = [label.get_window_extent().x1 for label in ax.get_xticklabels()]
    columns = [ax.transData.transform((column, 0))[0] for column in range(n_classes)]
    column_width = columns[1] - columns[0]
    assert right_ends == pytest.approx(columns, abs=column_width / 4)
    assert ax.yaxis.label.get_window_extent().x0 >= 0
    assert ax.xaxis.label.get_window_extent().y0 >= 0
    assert not any(label.get_parse_math() for label in ax.get_xticklabels())
    assert not any(label.get_parse_math() for label in ax.get_yticklabels())
