from artifact_torch.nn.callbacks import (
    BackwardHookArrayCallback,
    BackwardHookArrayCollectionCallback,
    BackwardHookPlotCallback,
    BackwardHookPlotCollectionCallback,
    BackwardHookScoreCallback,
    BackwardHookScoreCollectionCallback,
    ForwardHookArrayCallback,
    ForwardHookArrayCollectionCallback,
    ForwardHookPlotCallback,
    ForwardHookPlotCollectionCallback,
    ForwardHookScoreCallback,
    ForwardHookScoreCollectionCallback,
    LossCallback,
    ModelIOArrayCallback,
    ModelIOArrayCollectionCallback,
    ModelIOPlotCallback,
    ModelIOPlotCollectionCallback,
    ModelIOScoreCallback,
    ModelIOScoreCollectionCallback,
)
from artifact_torch.nn.plans import (
    BackwardHookPlan,
    BackwardHookPlanBuildContext,
    ForwardHookPlan,
    ForwardHookPlanBuildContext,
    ModelIOPlan,
    ModelIOPlanBuildContext,
)

from tests._support.callbacks import (
    GradientNorm,
    OutputArray,
    OutputArrays,
    OutputMean,
    OutputPlot,
    OutputPlots,
    OutputRange,
    ResidualArray,
    ResidualArrays,
    ResidualMean,
    ResidualPlot,
    ResidualPlots,
    ResidualRange,
)
from tests._support.models import LinearModel, PairInput, PairOutput


class OutputPlan(ForwardHookPlan[LinearModel]):
    @classmethod
    def _get_score_callbacks(
        cls, context: ForwardHookPlanBuildContext
    ) -> list[ForwardHookScoreCallback[LinearModel]]:
        return [OutputMean(period=1, writer=context.score_writer)]

    @classmethod
    def _get_array_callbacks(
        cls, context: ForwardHookPlanBuildContext
    ) -> list[ForwardHookArrayCallback[LinearModel]]:
        return [OutputArray(period=1, writer=context.array_writer)]

    @classmethod
    def _get_plot_callbacks(
        cls, context: ForwardHookPlanBuildContext
    ) -> list[ForwardHookPlotCallback[LinearModel]]:
        return [OutputPlot(period=1, writer=context.plot_writer)]

    @classmethod
    def _get_score_collection_callbacks(
        cls, context: ForwardHookPlanBuildContext
    ) -> list[ForwardHookScoreCollectionCallback[LinearModel]]:
        return [OutputRange(period=1, writer=context.score_collection_writer)]

    @classmethod
    def _get_array_collection_callbacks(
        cls, context: ForwardHookPlanBuildContext
    ) -> list[ForwardHookArrayCollectionCallback[LinearModel]]:
        return [OutputArrays(period=1, writer=context.array_collection_writer)]

    @classmethod
    def _get_plot_collection_callbacks(
        cls, context: ForwardHookPlanBuildContext
    ) -> list[ForwardHookPlotCollectionCallback[LinearModel]]:
        return [OutputPlots(period=1, writer=context.plot_collection_writer)]


class GradientPlan(BackwardHookPlan[LinearModel]):
    @classmethod
    def _get_score_callbacks(
        cls, context: BackwardHookPlanBuildContext
    ) -> list[BackwardHookScoreCallback[LinearModel]]:
        return [GradientNorm(period=1, writer=context.score_writer)]

    @classmethod
    def _get_array_callbacks(
        cls, context: BackwardHookPlanBuildContext
    ) -> list[BackwardHookArrayCallback[LinearModel]]:
        return []

    @classmethod
    def _get_plot_callbacks(
        cls, context: BackwardHookPlanBuildContext
    ) -> list[BackwardHookPlotCallback[LinearModel]]:
        return []

    @classmethod
    def _get_score_collection_callbacks(
        cls, context: BackwardHookPlanBuildContext
    ) -> list[BackwardHookScoreCollectionCallback[LinearModel]]:
        return []

    @classmethod
    def _get_array_collection_callbacks(
        cls, context: BackwardHookPlanBuildContext
    ) -> list[BackwardHookArrayCollectionCallback[LinearModel]]:
        return []

    @classmethod
    def _get_plot_collection_callbacks(
        cls, context: BackwardHookPlanBuildContext
    ) -> list[BackwardHookPlotCollectionCallback[LinearModel]]:
        return []


class LossPlan(ModelIOPlan[PairInput, PairOutput]):
    @classmethod
    def _get_score_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOScoreCallback[PairInput, PairOutput]]:
        return [LossCallback(period=1, writer=context.score_writer)]

    @classmethod
    def _get_array_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOArrayCallback[PairInput, PairOutput]]:
        return []

    @classmethod
    def _get_plot_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOPlotCallback[PairInput, PairOutput]]:
        return []

    @classmethod
    def _get_score_collection_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOScoreCollectionCallback[PairInput, PairOutput]]:
        return []

    @classmethod
    def _get_array_collection_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOArrayCollectionCallback[PairInput, PairOutput]]:
        return []

    @classmethod
    def _get_plot_collection_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOPlotCollectionCallback[PairInput, PairOutput]]:
        return []


class EverySecondEpochLossPlan(LossPlan):
    @classmethod
    def _get_score_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOScoreCallback[PairInput, PairOutput]]:
        return [LossCallback(period=2, writer=context.score_writer)]


class ResidualPlan(ModelIOPlan[PairInput, PairOutput]):
    @classmethod
    def _get_score_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOScoreCallback[PairInput, PairOutput]]:
        return [ResidualMean(period=1, writer=context.score_writer)]

    @classmethod
    def _get_array_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOArrayCallback[PairInput, PairOutput]]:
        return [ResidualArray(period=1, writer=context.array_writer)]

    @classmethod
    def _get_plot_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOPlotCallback[PairInput, PairOutput]]:
        return [ResidualPlot(period=1, writer=context.plot_writer)]

    @classmethod
    def _get_score_collection_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOScoreCollectionCallback[PairInput, PairOutput]]:
        return [ResidualRange(period=1, writer=context.score_collection_writer)]

    @classmethod
    def _get_array_collection_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOArrayCollectionCallback[PairInput, PairOutput]]:
        return [ResidualArrays(period=1, writer=context.array_collection_writer)]

    @classmethod
    def _get_plot_collection_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOPlotCollectionCallback[PairInput, PairOutput]]:
        return [ResidualPlots(period=1, writer=context.plot_collection_writer)]
