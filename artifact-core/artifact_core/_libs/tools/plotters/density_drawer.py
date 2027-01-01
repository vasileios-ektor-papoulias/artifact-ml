import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba

from artifact_core._base.typing.artifact_result import Array


class DensityDrawer:
    @staticmethod
    def draw_bins(
        ax: Axes, arr_bins: Array, color: str, alpha: float, label: str | None = None
    ) -> None:
        if len(arr_bins) == 0:
            return
        left_edges, right_edges, density = arr_bins[:, :3].T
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

    @staticmethod
    def draw_curve(ax: Axes, arr_curve: Array, color: str) -> None:
        points, smoothed_density = arr_curve.T
        if len(arr_curve) == 0 or np.isnan(smoothed_density).any():
            return
        ax.plot(points, smoothed_density, color=to_rgba(c=color))
