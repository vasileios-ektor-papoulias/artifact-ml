from artifact_experiment.tracking import DataSplit
from artifact_torch.nn.plans import ForwardHookPlan
from artifact_torch.nn.routines import DataLoaderRoutine

from demos.regression.loss_plan import LossPlan
from demos.regression.model import MLPInput, MLPOutput, MLPRegressor


class LossRoutine(DataLoaderRoutine[MLPRegressor, MLPInput, MLPOutput]):
    @classmethod
    def _get_model_io_plan(cls, data_split: DataSplit) -> type[LossPlan] | None:
        return LossPlan

    @classmethod
    def _get_forward_hook_plan(
        cls, data_split: DataSplit
    ) -> type[ForwardHookPlan[MLPRegressor]] | None:
        return None
