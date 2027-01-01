from abc import abstractmethod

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

from demos.binary_classification.config.constants import (
    LOADER_VALIDATION_PERIOD,
    TRAIN_DIAGNOSTICS_PERIOD,
)
from demos.binary_classification.contracts.workflow import WorkflowInput, WorkflowOutput


class LossModelIOPlan(ModelIOPlan[WorkflowInput, WorkflowOutput]):
    @classmethod
    @abstractmethod
    def _get_loss_period(cls) -> int: ...

    @classmethod
    def _get_score_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOScoreCallback[WorkflowInput, WorkflowOutput]]:
        return [LossCallback(period=cls._get_loss_period(), writer=context.score_writer)]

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


class DataLoaderModelIOPlan(LossModelIOPlan):
    @classmethod
    def _get_loss_period(cls) -> int:
        return LOADER_VALIDATION_PERIOD


class TrainDiagnosticsModelIOPlan(LossModelIOPlan):
    @classmethod
    def _get_loss_period(cls) -> int:
        return TRAIN_DIAGNOSTICS_PERIOD
