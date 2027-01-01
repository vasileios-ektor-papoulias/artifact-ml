from typing import Any

from artifact_experiment.tracking import DataSplit
from artifact_torch.nn import Model
from artifact_torch.nn.plans import ForwardHookPlan, ModelIOPlan
from artifact_torch.nn.routines import DataLoaderRoutine

from demos.table_comparison.components.plans.forward_hook import DemoForwardHookPlan
from demos.table_comparison.components.plans.model_io import DemoModelIOPlan
from demos.table_comparison.contracts.workflow import WorkflowInput, WorkflowOutput


class DemoLoaderRoutine(
    DataLoaderRoutine[Model[Any, WorkflowOutput], WorkflowInput, WorkflowOutput]
):
    @classmethod
    def _get_model_io_plan(
        cls, data_split: DataSplit
    ) -> type[ModelIOPlan[WorkflowInput, WorkflowOutput]] | None:
        if data_split is DataSplit.TRAIN:
            return DemoModelIOPlan
        return None

    @classmethod
    def _get_forward_hook_plan(
        cls, data_split: DataSplit
    ) -> type[ForwardHookPlan[Model[Any, Any]]] | None:
        if data_split is DataSplit.TRAIN:
            return DemoForwardHookPlan
        return None
