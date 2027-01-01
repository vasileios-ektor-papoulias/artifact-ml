from artifact_experiment.tracking import DataSplit
from artifact_torch.nn.plans import ForwardHookPlan
from artifact_torch.nn.routines import DataLoaderRoutine

from demos.multiclass_classification.loss_plan import LossPlan
from demos.multiclass_classification.model import MLPClassifier, MLPInput, MLPOutput


class LossRoutine(DataLoaderRoutine[MLPClassifier, MLPInput, MLPOutput]):
    @classmethod
    def _get_model_io_plan(cls, data_split: DataSplit) -> type[LossPlan] | None:
        return LossPlan

    @classmethod
    def _get_forward_hook_plan(
        cls, data_split: DataSplit
    ) -> type[ForwardHookPlan[MLPClassifier]] | None:
        return None
