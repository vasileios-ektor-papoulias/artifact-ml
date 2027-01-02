import numpy as np
import pytest
from artifact_core._libs.artifacts.regression.scatter.drawer import (
    ScatterConfig,
    ScatterDrawer,
    ScatterLabels,
)
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.lines import AxLine


@pytest.mark.parametrize("y_axis", ["Predicted MaxHR", "Predicted cost in $", r"$\frac$"])
def test_draw(set_agg_backend: None, close_all_figs_after_test: None, y_axis: str) -> None:
    fig = ScatterDrawer.draw(
        arr_points=np.array([[1.0, 2.0], [3.0, 4.0]]),
        labels=ScatterLabels(title="Title", x_axis="x", y_axis=y_axis, reference="Reference"),
        reference_start=(0.0, 1.0),
        reference_slope=2.0,
        config=ScatterConfig(figsize=(5.0, 4.0), dpi=90),
    )
    FigureCanvasAgg(figure=fig).draw()
    (ax,) = fig.axes
    (line,) = ax.lines
    legend = ax.get_legend()
    assert isinstance(line, AxLine)
    assert legend is not None
    assert (ax.get_title(), ax.get_xlabel(), ax.get_ylabel()) == ("Title", "x", y_axis)
    assert [text.get_text() for text in legend.get_texts()] == ["Reference"]
    assert (line.get_xy1(), line.get_slope()) == ((0.0, 1.0), 2.0)
    assert (tuple(fig.get_size_inches()), fig.get_dpi()) == ((5.0, 4.0), 90)
    np.testing.assert_array_equal(ax.collections[0].get_offsets(), [[1, 2], [3, 4]])


def test_draw_with_long_names() -> None:
    target_name = "the median price of the houses sold in each district of the city, in euros"
    fig = ScatterDrawer.draw(
        arr_points=np.array([[1.0, 2.0], [3.0, 4.0]]),
        labels=ScatterLabels(
            title="Title",
            x_axis=f"True {target_name}",
            y_axis=f"Predicted {target_name}",
            reference="Reference",
        ),
        reference_start=(0.0, 0.0),
        reference_slope=1.0,
        config=ScatterConfig(),
    )
    FigureCanvasAgg(figure=fig).draw()
    for label in [fig.axes[0].xaxis.label, fig.axes[0].yaxis.label]:
        extent = label.get_window_extent()
        assert extent.x0 >= 0 and extent.y0 >= 0
        assert extent.x1 <= fig.bbox.width and extent.y1 <= fig.bbox.height
