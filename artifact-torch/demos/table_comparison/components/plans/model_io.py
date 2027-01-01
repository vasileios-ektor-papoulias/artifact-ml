from artifact_torch.nn.callbacks.model_io import (
    LossCallback,
    ModelIOArrayCallback,
    ModelIOArrayCollectionCallback,
    ModelIOPlotCallback,
    ModelIOPlotCollectionCallback,
    ModelIOScoreCallback,
    ModelIOScoreCollectionCallback,
)
from artifact_torch.nn.plans import ModelIOPlan, ModelIOPlanBuildContext

from demos.table_comparison.config.constants import TRAIN_LOADER_ROUTINE_PERIOD
from demos.table_comparison.contracts.workflow import WorkflowInput, WorkflowOutput


class DemoModelIOPlan(ModelIOPlan[WorkflowInput, WorkflowOutput]):
    @classmethod
    def _get_score_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOScoreCallback[WorkflowInput, WorkflowOutput]]:
        return [LossCallback(period=TRAIN_LOADER_ROUTINE_PERIOD, writer=context.score_writer)]

    @classmethod
    def _get_array_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOArrayCallback[WorkflowInput, WorkflowOutput]]:
        _ = context
        return []

    @classmethod
    def _get_plot_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOPlotCallback[WorkflowInput, WorkflowOutput]]:
        _ = context
        return []

    @classmethod
    def _get_score_collection_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOScoreCollectionCallback[WorkflowInput, WorkflowOutput]]:
        _ = context
        return []

    @classmethod
    def _get_array_collection_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOArrayCollectionCallback[WorkflowInput, WorkflowOutput]]:
        _ = context
        return []

    @classmethod
    def _get_plot_collection_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOPlotCollectionCallback[WorkflowInput, WorkflowOutput]]:
        _ = context
        return []
