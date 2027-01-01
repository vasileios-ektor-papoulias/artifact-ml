import pytest
from artifact_torch._base.components.plans.backward_hook import BackwardHookPlanBuildContext
from artifact_torch._base.components.resources.hook import HookCallbackResources

from tests._support.data import build_batch
from tests._support.models import LinearModel
from tests._support.plans import GradientPlan


def test_execute_valid() -> None:
    model = LinearModel(weight=4.0)
    plan = GradientPlan.build(context=BackwardHookPlanBuildContext(tracking_queue=None))
    resources = HookCallbackResources(model=model, step=1)
    assert plan.attach(resources=resources)
    model.backpropagate(model_input=build_batch(features=[1.0], targets=[2.0]))
    plan.execute(resources=resources)
    assert plan.scores == {"GRADIENT_NORM": pytest.approx(4.0)}
    assert plan.arrays == {}
