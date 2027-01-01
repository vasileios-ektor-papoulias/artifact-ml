from artifact_torch.nn.callbacks import LossCallback, ModelIOScoreCallback
from artifact_torch.nn.plans import ModelIOPlanBuildContext

from demos.multiclass_classification.config import VALIDATION_PERIOD
from demos.multiclass_classification.model import MLPInput, MLPOutput
from demos.shared.scores_only_plan import ScoresOnlyPlan


class LossPlan(ScoresOnlyPlan[MLPInput, MLPOutput]):
    @classmethod
    def _get_score_callbacks(
        cls, context: ModelIOPlanBuildContext
    ) -> list[ModelIOScoreCallback[MLPInput, MLPOutput]]:
        return [LossCallback(period=VALIDATION_PERIOD, writer=context.score_writer)]
