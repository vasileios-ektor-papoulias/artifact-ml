from artifact_torch.nn.callbacks import (
    LossCallback,
    ModelIOArrayCallback,
    ModelIOArrayCollectionCallback,
    ModelIOPlotCallback,
    ModelIOPlotCollectionCallback,
    ModelIOScoreCallback,
    ModelIOScoreCollectionCallback,
)
from artifact_torch.nn.plans import ModelIOPlan, ModelIOPlanBuildContext

from demos.multiclass_classification.config import VALIDATION_PERIOD
from demos.multiclass_classification.model import MLPInput, MLPOutput


class LossPlan(ModelIOPlan[MLPInput, MLPOutput]):
    @classmethod
    def _get_score_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOScoreCallback[MLPInput, MLPOutput]]:
        return [LossCallback(period=VALIDATION_PERIOD, writer=context.score_writer)]

    @classmethod
    def _get_array_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOArrayCallback[MLPInput, MLPOutput]]:
        return []

    @classmethod
    def _get_plot_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOPlotCallback[MLPInput, MLPOutput]]:
        return []

    @classmethod
    def _get_score_collection_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOScoreCollectionCallback[MLPInput, MLPOutput]]:
        return []

    @classmethod
    def _get_array_collection_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOArrayCollectionCallback[MLPInput, MLPOutput]]:
        return []

    @classmethod
    def _get_plot_collection_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOPlotCollectionCallback[MLPInput, MLPOutput]]:
        return []
