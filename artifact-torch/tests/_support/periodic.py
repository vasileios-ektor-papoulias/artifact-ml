from artifact_torch._base.components.callbacks.periodic import (
    PeriodicCacheCallback,
    PeriodicCallback,
    PeriodicTrackingCallback,
)
from artifact_torch._base.components.resources.periodic import (
    PeriodicCacheCallbackResources,
    PeriodicCallbackResources,
    PeriodicTrackingCallbackResources,
)


class RecordingCallback(PeriodicCallback[PeriodicCallbackResources]):
    def __init__(self, period: int):
        super().__init__(period=period)
        self.steps: list[int] = []

    def _execute(self, resources: PeriodicCallbackResources) -> None:
        self.steps.append(resources.step)


class StepCacheCallback(PeriodicCacheCallback[PeriodicCacheCallbackResources, float]):
    def _compute(self, resources: PeriodicCacheCallbackResources) -> float:
        return float(resources.step)


class StepTrackingCallback(PeriodicTrackingCallback[PeriodicTrackingCallbackResources, float]):
    def _compute(self, resources: PeriodicTrackingCallbackResources) -> float:
        return float(resources.step)
