import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from scipy.interpolate import make_interp_spline

from artifact_core._base.typing.artifact_result import Array


class DensityDrawer:
    _n_curve_points = 200
    _max_spline_degree = 3

    @classmethod
    def draw(
        cls,
        ax: Axes,
        arr_bins: Array,
        arr_curve: Array,
        color: str,
        alpha: float,
        enable_kde: bool,
        label: str | None = None,
    ) -> None:
        if len(arr_bins) == 0:
            return
        cls._draw_bins(ax=ax, arr_bins=arr_bins, color=color, alpha=alpha, label=label)
        if enable_kde:
            cls._draw_curve(ax=ax, arr_curve=arr_curve, color=color)

    @staticmethod
    def _draw_bins(ax: Axes, arr_bins: Array, color: str, alpha: float, label: str | None) -> None:
        left_edges, right_edges, density, _ = arr_bins.T
        # Each bin is given to seaborn as one value that weighs as much as the bin holds.
        sns.histplot(
            x=(left_edges + right_edges) / 2,
            weights=density * (right_edges - left_edges),
            bins=[*left_edges, right_edges[-1]],
            stat="density",
            color=color,
            alpha=alpha,
            label=label,
            ax=ax,
        )

    @classmethod
    def _draw_curve(cls, ax: Axes, arr_curve: Array, color: str) -> None:
        left_edges, right_edges, _, smoothed_density = arr_curve.T
        if np.isnan(smoothed_density).any():
            return
        spline = make_interp_spline(
            x=(left_edges + right_edges) / 2,
            y=smoothed_density,
            k=min(cls._max_spline_degree, len(arr_curve) - 1),
        )
        points = np.linspace(start=left_edges[0], stop=right_edges[-1], num=cls._n_curve_points)
        ax.plot(points, np.clip(spline(points), a_min=0, a_max=None), color=to_rgba(c=color))
