import numpy as np
import pytest
from artifact_torch._base.components.plans.forward_hook import ForwardHookPlanBuildContext
from artifact_torch._base.components.resources.hook import HookCallbackResources

from tests._support.data import build_batch
from tests._support.models import LinearModel
from tests._support.plans import OutputPlan


def test_execute_valid() -> None:
    model = LinearModel(weight=2.0)
    plan = OutputPlan.build(context=ForwardHookPlanBuildContext(tracking_queue=None))
    resources = HookCallbackResources(model=model, step=1)
    assert plan.attach(resources=resources)
    model(build_batch(features=[1.0, 3.0], targets=[0.0, 0.0]))
    plan.execute(resources=resources)
    assert plan.scores == {"OUTPUT_MEAN": pytest.approx(4.0)}
    np.testing.assert_allclose(plan.arrays["OUTPUT_ARRAY"], [2.0, 6.0])
    assert list(plan.plots) == ["OUTPUT_PLOT"]
    assert plan.score_collections == {"OUTPUT_RANGE": {"min": 2.0, "max": 6.0}}
    assert list(plan.array_collections) == ["OUTPUT_ARRAYS"]
    assert list(plan.plot_collections) == ["OUTPUT_PLOTS"]
