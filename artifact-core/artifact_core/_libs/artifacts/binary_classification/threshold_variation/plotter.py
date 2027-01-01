from collections.abc import Hashable, Mapping, Sequence

from matplotlib.figure import Figure

from artifact_core._libs.artifacts.binary_classification.threshold_variation.curves import (
    ThresholdVariationCurveCalculator,
    ThresholdVariationCurveType,
)
from artifact_core._libs.artifacts.shared.threshold_variation.calculator import (
    ThresholdVariationMetricCalculator,
)
from artifact_core._libs.artifacts.shared.threshold_variation.curve_drawer import (
    CurveConfig,
    CurveDrawer,
    CurveLabels,
)
from artifact_core._libs.artifacts.shared.threshold_variation.roc_pr_plotter import (
    ROCPRCurvePlotter,
)


class ThresholdVariationCurvePlotter:
    @classmethod
    def plot_multiple(
        cls,
        curve_types: Sequence[ThresholdVariationCurveType],
        true: Mapping[Hashable, bool],
        probs: Mapping[Hashable, float],
        config: CurveConfig = CurveConfig(),
    ) -> Mapping[ThresholdVariationCurveType, Figure]:
        dict_plots = {
            curve_type: cls.plot(curve_type=curve_type, true=true, probs=probs, config=config)
            for curve_type in curve_types
        }
        return dict_plots

    @classmethod
    def plot(
        cls,
        curve_type: ThresholdVariationCurveType,
        true: Mapping[Hashable, bool],
        probs: Mapping[Hashable, float],
        config: CurveConfig = CurveConfig(),
    ) -> Figure:
        if curve_type is ThresholdVariationCurveType.ROC:
            return ROCPRCurvePlotter.plot_roc(true=true, probs=probs, config=config)
        elif curve_type is ThresholdVariationCurveType.PR:
            return ROCPRCurvePlotter.plot_pr(true=true, probs=probs, config=config)
        elif curve_type is ThresholdVariationCurveType.DET:
            return cls._plot_det(true=true, probs=probs, config=config)
        elif curve_type is ThresholdVariationCurveType.RECALL_THRESHOLD:
            return cls._plot_recall_threshold(true=true, probs=probs, config=config)
        elif curve_type is ThresholdVariationCurveType.PRECISION_THRESHOLD:
            return cls._plot_precision_threshold(true=true, probs=probs, config=config)
        else:
            raise ValueError(f"Unsupported curve type: {curve_type}")

    @staticmethod
    def _plot_det(
        true: Mapping[Hashable, bool], probs: Mapping[Hashable, float], config: CurveConfig
    ) -> Figure:
        arr_curve = ThresholdVariationCurveCalculator.compute(
            curve_type=ThresholdVariationCurveType.DET, true=true, probs=probs
        )
        if len(arr_curve) == 0:
            return CurveDrawer.draw_note(
                note="Decision Error Tradeoff (DET) Curve (needs both classes)", config=config
            )
        labels = CurveLabels(
            curve="DET",
            title="Decision Error Tradeoff (DET) Curve",
            x_axis="False Positive Rate (FPR)",
            y_axis="False Negative Rate (FNR)",
            legend_location="upper right",
        )
        return CurveDrawer.draw_with_diagonal(
            arr_points=arr_curve, labels=labels, config=config, diagonal=((0, 1), (1, 0))
        )

    @staticmethod
    def _plot_recall_threshold(
        true: Mapping[Hashable, bool], probs: Mapping[Hashable, float], config: CurveConfig
    ) -> Figure:
        arr_curve = ThresholdVariationCurveCalculator.compute(
            curve_type=ThresholdVariationCurveType.RECALL_THRESHOLD, true=true, probs=probs
        )
        if len(arr_curve) == 0:
            return CurveDrawer.draw_note(
                note="Recall-Threshold Curve (needs both classes)", config=config
            )
        labels = CurveLabels(
            curve="Recall-Threshold",
            title="Recall-Threshold Curve",
            x_axis="Decision Threshold",
            y_axis="Recall",
            legend_location="best",
        )
        return CurveDrawer.draw_with_diagonal(
            arr_points=arr_curve, labels=labels, config=config, diagonal=((0, 1), (1, 0))
        )

    @staticmethod
    def _plot_precision_threshold(
        true: Mapping[Hashable, bool], probs: Mapping[Hashable, float], config: CurveConfig
    ) -> Figure:
        arr_curve = ThresholdVariationCurveCalculator.compute(
            curve_type=ThresholdVariationCurveType.PRECISION_THRESHOLD, true=true, probs=probs
        )
        labels = CurveLabels(
            curve="Precision-Threshold",
            title="Precision-Threshold Curve",
            x_axis="Decision Threshold",
            y_axis="Precision",
            legend_location="best",
        )
        return CurveDrawer.draw_with_level(
            arr_points=arr_curve,
            labels=labels,
            config=config,
            level=ThresholdVariationMetricCalculator.compute_prevalence(true=true),
        )
