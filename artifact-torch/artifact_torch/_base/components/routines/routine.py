from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from artifact_core.typing import (
    Array,
    ArrayCollection,
    Plot,
    PlotCollection,
    Score,
    ScoreCollection,
)
from artifact_experiment.spi.plans import CallbackExecutionPlan

from artifact_torch._base.model.base import Model

ModelTCov = TypeVar("ModelTCov", bound=Model[Any, Any], covariant=True)


@dataclass(frozen=True)
class RoutineResources(Generic[ModelTCov]):
    model: ModelTCov
    n_epochs_elapsed: int


ModelTContr = TypeVar("ModelTContr", bound=Model[Any, Any], contravariant=True)


class PlanExecutionRoutine(ABC, Generic[ModelTContr]):
    def __init__(self, plans: Sequence[CallbackExecutionPlan]):
        self._plans = plans

    @property
    def scores(self) -> Mapping[str, Score]:
        scores: dict[str, Score] = {}
        for plan in self._plans:
            scores.update(plan.scores)
        return scores

    @property
    def arrays(self) -> Mapping[str, Array]:
        arrays: dict[str, Array] = {}
        for plan in self._plans:
            arrays.update(plan.arrays)
        return arrays

    @property
    def plots(self) -> Mapping[str, Plot]:
        plots: dict[str, Plot] = {}
        for plan in self._plans:
            plots.update(plan.plots)
        return plots

    @property
    def score_collections(self) -> Mapping[str, ScoreCollection]:
        score_collections: dict[str, ScoreCollection] = {}
        for plan in self._plans:
            score_collections.update(plan.score_collections)
        return score_collections

    @property
    def array_collections(self) -> Mapping[str, ArrayCollection]:
        array_collections: dict[str, ArrayCollection] = {}
        for plan in self._plans:
            array_collections.update(plan.array_collections)
        return array_collections

    @property
    def plot_collections(self) -> Mapping[str, PlotCollection]:
        plot_collections: dict[str, PlotCollection] = {}
        for plan in self._plans:
            plot_collections.update(plan.plot_collections)
        return plot_collections

    @abstractmethod
    def execute(self, resources: RoutineResources[ModelTContr]): ...

    def clear_cache(self):
        for plan in self._plans:
            plan.clear_cache()
