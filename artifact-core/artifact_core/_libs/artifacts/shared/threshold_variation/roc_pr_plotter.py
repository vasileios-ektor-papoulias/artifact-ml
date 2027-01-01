from collections.abc import Hashable, Mapping

from matplotlib.figure import Figure

from artifact_core._libs.artifacts.shared.threshold_variation.calculator import (
    ThresholdVariationMetric,
    ThresholdVariationMetricCalculator,
)
from artifact_core._libs.artifacts.shared.threshold_variation.curve_drawer import (
    CurveConfig,
    CurveDrawer,
    CurveLabels,
)
from artifact_core._libs.artifacts.shared.threshold_variation.roc_pr_curves import (
    ROCPRCurveCalculator,
)


class ROCPRCurvePlotter:
    _roc_title = "Receiver Operator Characteristic (ROC) Curve"
    _pr_title = "Precision–Recall Curve"

    @classmethod
    def plot_roc(
        cls,
        true: Mapping[Hashable, bool],
        probs: Mapping[Hashable, float],
        subject: str | None = None,
        config: CurveConfig = CurveConfig(),
    ) -> Figure:
        arr_curve = ROCPRCurveCalculator.compute_roc(true=true, probs=probs)
        title = cls._get_title(title=cls._roc_title, subject=subject)
        if len(arr_curve) == 0:
            reason = (
                "needs both classes"
                if subject is None
                else "needs items of the class and of other classes"
            )
            return CurveDrawer.draw_note(note=f"{title}\n({reason})", config=config)
        roc_auc = ThresholdVariationMetricCalculator.compute(
            metric_type=ThresholdVariationMetric.ROC_AUC, true=true, probs=probs
        )
        labels = CurveLabels(
            curve=f"ROC (AUC={roc_auc:.3f})",
            title=title,
            x_axis="False Positive Rate (FPR)",
            y_axis="Recall/ True Positive Rate (TPR)",
            legend_location="lower right",
        )
        return CurveDrawer.draw_with_diagonal(
            arr_points=arr_curve, labels=labels, config=config, diagonal=((0, 0), (1, 1))
        )

    @classmethod
    def plot_pr(
        cls,
        true: Mapping[Hashable, bool],
        probs: Mapping[Hashable, float],
        subject: str | None = None,
        config: CurveConfig = CurveConfig(),
    ) -> Figure:
        pr_auc = ThresholdVariationMetricCalculator.compute(
            metric_type=ThresholdVariationMetric.PR_AUC, true=true, probs=probs
        )
        labels = CurveLabels(
            curve=f"PR (PR-AUC (AP)={pr_auc:.3f})",
            title=cls._get_title(title=cls._pr_title, subject=subject),
            x_axis="Recall",
            y_axis="Precision",
            legend_location="lower left",
        )
        return CurveDrawer.draw_with_level(
            arr_points=ROCPRCurveCalculator.compute_pr(true=true, probs=probs),
            labels=labels,
            config=config,
            level=ThresholdVariationMetricCalculator.compute_prevalence(true=true),
        )

    @staticmethod
    def _get_title(title: str, subject: str | None) -> str:
        if subject is None:
            return title
        return f"{title}\n{subject}"
