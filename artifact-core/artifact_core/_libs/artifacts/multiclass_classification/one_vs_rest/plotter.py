from collections.abc import Hashable, Mapping, Sequence

from matplotlib.figure import Figure

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.multiclass_classification.one_vs_rest.splitter import (
    OneVsRestSplitter,
)
from artifact_core._libs.artifacts.shared.threshold_variation.curve_drawer import (
    CurveConfig,
    CurveDrawer,
)
from artifact_core._libs.artifacts.shared.threshold_variation.roc_pr_plotter import (
    ROCPRCurvePlotter,
)


class OneVsRestCurvePlotter:
    @staticmethod
    def plot_roc_curves(
        true: Mapping[Hashable, int],
        probs: Mapping[Hashable, Array],
        class_names: Sequence[str],
        config: CurveConfig = CurveConfig(),
    ) -> dict[str, Figure]:
        class_to_plot: dict[str, Figure] = {}
        for class_idx, class_name in enumerate(class_names):
            split = OneVsRestSplitter.split(true=true, probs=probs, class_idx=class_idx)
            class_to_plot[class_name] = ROCPRCurvePlotter.plot_roc(
                true=split.true, probs=split.probs, subject=class_name, config=config
            )
        return class_to_plot

    @staticmethod
    def plot_pr_curves(
        true: Mapping[Hashable, int],
        probs: Mapping[Hashable, Array],
        class_names: Sequence[str],
        config: CurveConfig = CurveConfig(),
    ) -> dict[str, Figure]:
        class_to_plot: dict[str, Figure] = {}
        for class_idx, class_name in enumerate(class_names):
            split = OneVsRestSplitter.split(true=true, probs=probs, class_idx=class_idx)
            if any(split.true.values()):
                class_to_plot[class_name] = ROCPRCurvePlotter.plot_pr(
                    true=split.true, probs=split.probs, subject=class_name, config=config
                )
            else:
                class_to_plot[class_name] = CurveDrawer.draw_note(
                    note=f"Precision–Recall Curve\n{class_name}\n(needs items of the class)",
                    config=config,
                )
        return class_to_plot
