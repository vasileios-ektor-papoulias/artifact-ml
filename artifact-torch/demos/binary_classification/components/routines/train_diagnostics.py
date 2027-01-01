from typing import Any

from artifact_torch.nn import Model
from artifact_torch.nn.plans import BackwardHookPlan, ForwardHookPlan, ModelIOPlan
from artifact_torch.nn.routines import TrainDiagnosticsRoutine

from demos.binary_classification.components.plans.model_io import TrainDiagnosticsModelIOPlan
from demos.binary_classification.contracts.workflow import WorkflowInput, WorkflowOutput


class DemoTrainDiagnosticsRoutine(
    TrainDiagnosticsRoutine[Model[Any, Any], WorkflowInput, WorkflowOutput]
):
    @classmethod
    def _get_model_io_plan(cls) -> type[ModelIOPlan[WorkflowInput, WorkflowOutput]] | None:
        return TrainDiagnosticsModelIOPlan

    @classmethod
    def _get_forward_hook_plan(cls) -> type[ForwardHookPlan[Model[Any, Any]]] | None:
        return None

    @classmethod
    def _get_backward_hook_plan(cls) -> type[BackwardHookPlan[Model[Any, Any]]] | None:
        return None
