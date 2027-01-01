from typing import TypeVar

from artifact_torch.nn import ModelInput, ModelOutput
from artifact_torch.nn.callbacks import (
    ModelIOArrayCallback,
    ModelIOArrayCollectionCallback,
    ModelIOPlotCallback,
    ModelIOPlotCollectionCallback,
    ModelIOScoreCollectionCallback,
)
from artifact_torch.nn.plans import ModelIOPlan, ModelIOPlanBuildContext

ModelInputT = TypeVar("ModelInputT", bound=ModelInput)
ModelOutputT = TypeVar("ModelOutputT", bound=ModelOutput)


class ScoresOnlyPlan(ModelIOPlan[ModelInputT, ModelOutputT]):
    @classmethod
    def _get_array_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOArrayCallback[ModelInputT, ModelOutputT]]:
        return []

    @classmethod
    def _get_plot_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOPlotCallback[ModelInputT, ModelOutputT]]:
        return []

    @classmethod
    def _get_score_collection_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOScoreCollectionCallback[ModelInputT, ModelOutputT]]:
        return []

    @classmethod
    def _get_array_collection_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOArrayCollectionCallback[ModelInputT, ModelOutputT]]:
        return []

    @classmethod
    def _get_plot_collection_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOPlotCollectionCallback[ModelInputT, ModelOutputT]]:
        return []
