from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.binary_classification.threshold_variation.calculator import (
    ThresholdVariationMetric,
    ThresholdVariationMetricCalculator,
)
from artifact_core._libs.artifacts.binary_classification.threshold_variation.curves import (
    ThresholdVariationCurveCalculator,
    ThresholdVariationCurveType,
)


@dataclass(frozen=True)
class ThresholdVariationCurvePlotterConfig:
    dpi: int = 120
    figsize: tuple[float, float] = (6.0, 4.5)
    linewidth: float = 2.0
    alpha: float = 1.0
    color: str = "blue"
    show_baseline: bool = True
    linestyle_baseline: str = "--"
    linewidth_baseline: float = 1.0
    alpha_baseline: float = 1.0
    color_baseline: str = "black"


class ThresholdVariationCurvePlotter:
    @classmethod
    def plot_multiple(
        cls,
        curve_types: Sequence[ThresholdVariationCurveType],
        true: Mapping[Hashable, bool],
        probs: Mapping[Hashable, float],
        config: ThresholdVariationCurvePlotterConfig = ThresholdVariationCurvePlotterConfig(),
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
        config: ThresholdVariationCurvePlotterConfig = ThresholdVariationCurvePlotterConfig(),
    ) -> Figure:
        arr_curve = ThresholdVariationCurveCalculator.compute(
            curve_type=curve_type, true=true, probs=probs
        )
        if curve_type is ThresholdVariationCurveType.ROC:
            roc_auc = ThresholdVariationMetricCalculator.compute(
                metric_type=ThresholdVariationMetric.ROC_AUC, true=true, probs=probs
            )
            fig = cls._plot_roc(arr_curve=arr_curve, roc_auc=roc_auc, config=config)
        elif curve_type is ThresholdVariationCurveType.PR:
            pr_auc = ThresholdVariationMetricCalculator.compute(
                metric_type=ThresholdVariationMetric.PR_AUC, true=true, probs=probs
            )
            fig = cls._plot_pr(
                arr_curve=arr_curve,
                pr_auc=pr_auc,
                prevalence=cls._compute_prevalence(true=true),
                config=config,
            )
        elif curve_type is ThresholdVariationCurveType.DET:
            fig = cls._plot_det(arr_curve=arr_curve, config=config)
        elif curve_type is ThresholdVariationCurveType.RECALL_THRESHOLD:
            fig = cls._plot_recall_threshold(arr_curve=arr_curve, config=config)
        elif curve_type is ThresholdVariationCurveType.PRECISION_THRESHOLD:
            fig = cls._plot_precision_threshold(
                arr_curve=arr_curve,
                prevalence=cls._compute_prevalence(true=true),
                config=config,
            )
        else:
            raise ValueError(f"Unsupported curve type: {curve_type}")
        plt.close(fig)
        return fig

    @classmethod
    def _plot_roc(
        cls,
        arr_curve: Array,
        roc_auc: float,
        config: ThresholdVariationCurvePlotterConfig,
    ) -> Figure:
        if len(arr_curve) == 0:
            return cls._empty_fig(
                config=config,
                note="Receiver Operator Characteristic (ROC) Curve (needs both classes)",
            )
        fpr, tpr, _ = arr_curve.T
        fig, ax = plt.subplots(figsize=config.figsize, dpi=config.dpi)
        ax.plot(
            fpr,
            tpr,
            lw=config.linewidth,
            color=config.color,
            alpha=config.alpha,
            label=f"ROC (AUC={roc_auc:.3f})",
        )
        if config.show_baseline:
            ax.plot(
                [0, 1],
                [0, 1],
                linestyle=config.linestyle_baseline,
                color=config.color_baseline,
                lw=config.linewidth_baseline,
                alpha=config.alpha_baseline,
                label="Baseline",
            )
        cls._decorate_axes(
            ax,
            title="Receiver Operator Characteristic (ROC) Curve",
            x="False Positive Rate (FPR)",
            y="Recall/ True Positive Rate (TPR)",
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.legend(loc="lower right")
        fig.tight_layout()
        return fig

    @classmethod
    def _plot_pr(
        cls,
        arr_curve: Array,
        pr_auc: float,
        prevalence: float,
        config: ThresholdVariationCurvePlotterConfig,
    ) -> Figure:
        recall, precision, _ = arr_curve.T
        fig, ax = plt.subplots(figsize=config.figsize, dpi=config.dpi)
        ax.plot(
            recall,
            precision,
            lw=config.linewidth,
            color=config.color,
            alpha=config.alpha,
            label=f"PR (PR-AUC (AP)={pr_auc:.3f})",
        )
        if config.show_baseline:
            ax.hlines(
                prevalence,
                xmin=0,
                xmax=1,
                linestyle=config.linestyle_baseline,
                colors=config.color_baseline,
                lw=config.linewidth_baseline,
                alpha=config.alpha_baseline,
                label=f"Baseline (π={prevalence:.2f})",
            )
        cls._decorate_axes(ax, title="Precision–Recall Curve", x="Recall", y="Precision")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.legend(loc="lower left")
        fig.tight_layout()
        return fig

    @classmethod
    def _plot_det(
        cls,
        arr_curve: Array,
        config: ThresholdVariationCurvePlotterConfig,
    ) -> Figure:
        if len(arr_curve) == 0:
            return cls._empty_fig(
                config=config, note="Decision Error Tradeoff (DET) Curve (needs both classes)"
            )
        fpr, fnr, _ = arr_curve.T
        fig, ax = plt.subplots(figsize=config.figsize, dpi=config.dpi)
        ax.plot(fpr, fnr, lw=config.linewidth, color=config.color, alpha=config.alpha, label="DET")
        if config.show_baseline:
            ax.plot(
                [0, 1],
                [1, 0],
                linestyle=config.linestyle_baseline,
                color=config.color_baseline,
                lw=config.linewidth_baseline,
                alpha=config.alpha_baseline,
                label="Baseline",
            )
        cls._decorate_axes(
            ax,
            title="Decision Error Tradeoff (DET) Curve",
            x="False Positive Rate (FPR)",
            y="False Negative Rate (FNR)",
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.legend(loc="upper right")
        fig.tight_layout()
        return fig

    @classmethod
    def _plot_recall_threshold(
        cls,
        arr_curve: Array,
        config: ThresholdVariationCurvePlotterConfig,
    ) -> Figure:
        if len(arr_curve) == 0:
            return cls._empty_fig(config=config, note="Recall-Threshold Curve (needs both classes)")
        thresholds, recall = arr_curve.T
        fig, ax = plt.subplots(figsize=config.figsize, dpi=config.dpi)
        ax.plot(
            thresholds,
            recall,
            lw=config.linewidth,
            color=config.color,
            alpha=config.alpha,
            label="Recall-Threshold",
        )
        if config.show_baseline:
            ax.plot(
                [0, 1],
                [1, 0],
                linestyle=config.linestyle_baseline,
                color=config.color_baseline,
                lw=config.linewidth_baseline,
                alpha=config.alpha_baseline,
                label="Baseline",
            )
        cls._decorate_axes(
            ax,
            title="Recall-Threshold Curve",
            x="Decision Threshold",
            y="Recall",
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.legend(loc="best")
        fig.tight_layout()
        return fig

    @classmethod
    def _plot_precision_threshold(
        cls,
        arr_curve: Array,
        prevalence: float,
        config: ThresholdVariationCurvePlotterConfig,
    ) -> Figure:
        thresholds, precision = arr_curve.T
        fig, ax = plt.subplots(figsize=config.figsize, dpi=config.dpi)
        ax.plot(
            thresholds,
            precision,
            lw=config.linewidth,
            color=config.color,
            alpha=config.alpha,
            label="Precision-Threshold",
        )
        if config.show_baseline:
            ax.hlines(
                prevalence,
                xmin=0,
                xmax=1,
                linestyle=config.linestyle_baseline,
                colors=config.color_baseline,
                lw=config.linewidth_baseline,
                alpha=config.alpha_baseline,
                label=f"Baseline (π={prevalence:.2f})",
            )
        cls._decorate_axes(
            ax,
            title="Precision-Threshold Curve",
            x="Decision Threshold",
            y="Precision",
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.legend(loc="best")
        fig.tight_layout()
        return fig

    @staticmethod
    def _decorate_axes(ax: Axes, *, title: str, x: str, y: str) -> None:
        ax.set_title(title)
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.6)

    @staticmethod
    def _compute_prevalence(true: Mapping[Hashable, bool]) -> float:
        return float(np.mean([bool(is_pos) for is_pos in true.values()]))

    @staticmethod
    def _empty_fig(config: ThresholdVariationCurvePlotterConfig, note: str) -> Figure:
        fig, ax = plt.subplots(figsize=config.figsize, dpi=config.dpi)
        ax.text(0.5, 0.5, note, ha="center", va="center", fontsize=11, alpha=0.8)
        ax.axis("off")
        fig.tight_layout()
        return fig
