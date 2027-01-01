import numpy as np
import pytest
from artifact_torch._base.components.plans.model_io import ModelIOPlanBuildContext
from artifact_torch._base.components.resources.hook import HookCallbackResources

from tests._support.data import build_batch
from tests._support.models import LinearModel
from tests._support.plans import ResidualPlan


def test_execute_valid() -> None:
    model = LinearModel(weight=2.0)
    plan = ResidualPlan.build(context=ModelIOPlanBuildContext(tracking_queue=None))
    resources = HookCallbackResources(model=model, step=1)
    assert plan.attach(resources=resources)
    model(build_batch(features=[1.0, 3.0], targets=[1.0, 2.0]))
    plan.execute(resources=resources)
    assert plan.scores == {"RESIDUAL_MEAN": pytest.approx(2.5)}
    np.testing.assert_allclose(plan.arrays["RESIDUAL_ARRAY"], [1.0, 4.0])
    assert list(plan.plots) == ["RESIDUAL_PLOT"]
    assert plan.score_collections == {"RESIDUAL_RANGE": {"min": 1.0, "max": 4.0}}
    assert list(plan.array_collections) == ["RESIDUAL_ARRAYS"]
    assert list(plan.plot_collections) == ["RESIDUAL_PLOTS"]
