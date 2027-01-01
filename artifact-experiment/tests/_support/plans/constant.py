from collections.abc import Sequence

from artifact_core.typing import Score
from artifact_experiment._base.components.handler_suites.tracking import (
    TrackingCallbackHandlerSuite,
)
from artifact_experiment._base.components.handlers.tracking import TrackingCallbackHandler
from artifact_experiment._base.components.plans.base import CallbackExecutionPlan
from artifact_experiment._base.components.plans.build_context import PlanBuildContext
from artifact_experiment._base.components.resources.tracking import TrackingCallbackResources

from tests._support.components.callbacks import ConstantTrackingCallback

ConstantHandlerSuite = TrackingCallbackHandlerSuite[
    TrackingCallbackHandler[ConstantTrackingCallback, TrackingCallbackResources, Score],
    ConstantTrackingCallback,
    TrackingCallbackResources,
]


class ConstantPlan(
    CallbackExecutionPlan[
        ConstantHandlerSuite,
        ConstantTrackingCallback,
        TrackingCallbackResources,
        PlanBuildContext,
    ]
):
    @classmethod
    def _get_handler_suite(cls) -> type[ConstantHandlerSuite]:
        return ConstantHandlerSuite

    @classmethod
    def _get_score_callbacks(cls, context: PlanBuildContext) -> Sequence[ConstantTrackingCallback]:
        return [ConstantTrackingCallback(base_key="SCORE", value=0.0)]

    @classmethod
    def _get_array_callbacks(cls, context: PlanBuildContext) -> Sequence[ConstantTrackingCallback]:
        return [ConstantTrackingCallback(base_key="ARRAY", value=1.0)]

    @classmethod
    def _get_plot_callbacks(cls, context: PlanBuildContext) -> Sequence[ConstantTrackingCallback]:
        return [ConstantTrackingCallback(base_key="PLOT", value=2.0)]

    @classmethod
    def _get_score_collection_callbacks(
        cls, context: PlanBuildContext
    ) -> Sequence[ConstantTrackingCallback]:
        return [ConstantTrackingCallback(base_key="SCORE_COLLECTION", value=3.0)]

    @classmethod
    def _get_array_collection_callbacks(
        cls, context: PlanBuildContext
    ) -> Sequence[ConstantTrackingCallback]:
        return [ConstantTrackingCallback(base_key="ARRAY_COLLECTION", value=4.0)]

    @classmethod
    def _get_plot_collection_callbacks(
        cls, context: PlanBuildContext
    ) -> Sequence[ConstantTrackingCallback]:
        return [ConstantTrackingCallback(base_key="PLOT_COLLECTION", value=5.0)]
