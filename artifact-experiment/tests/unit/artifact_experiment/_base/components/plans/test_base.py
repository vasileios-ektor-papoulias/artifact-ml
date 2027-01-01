from artifact_experiment._base.components.plans.build_context import PlanBuildContext
from artifact_experiment._base.components.resources.tracking import TrackingCallbackResources

from tests._support.plans.constant import ConstantPlan

EXPECTED_RESULTS = {
    "scores": {"SCORE": 0.0},
    "arrays": {"ARRAY": 1.0},
    "plots": {"PLOT": 2.0},
    "score_collections": {"SCORE_COLLECTION": 3.0},
    "array_collections": {"ARRAY_COLLECTION": 4.0},
    "plot_collections": {"PLOT_COLLECTION": 5.0},
}


def test_execute_valid() -> None:
    plan = ConstantPlan.build(context=PlanBuildContext(tracking_queue=None))
    plan.execute(resources=TrackingCallbackResources())
    assert {name: getattr(plan, name) for name in EXPECTED_RESULTS} == EXPECTED_RESULTS


def test_clear_cache_valid() -> None:
    plan = ConstantPlan.build(context=PlanBuildContext(tracking_queue=None))
    plan.execute(resources=TrackingCallbackResources())
    plan.clear_cache()
    assert {name: getattr(plan, name) for name in EXPECTED_RESULTS} == dict.fromkeys(
        EXPECTED_RESULTS, {}
    )
