from typing import Any, Generic, TypeVar

from artifact_core.typing import (
    Array,
    ArrayCollection,
    Plot,
    PlotCollection,
    Score,
    ScoreCollection,
)

from artifact_torch._base.components.routines.artifact import ArtifactRoutine
from artifact_torch._base.components.routines.loader import DataLoaderRoutine
from artifact_torch._base.components.routines.routine import RoutineResources
from artifact_torch._base.components.routines.train_diagnostics import TrainDiagnosticsRoutine
from artifact_torch._base.model.base import Model
from artifact_torch._base.model.io import ModelInput, ModelOutput

ModelTContr = TypeVar("ModelTContr", bound=Model[Any, Any], contravariant=True)
ModelInputTContr = TypeVar("ModelInputTContr", bound=ModelInput, contravariant=True)
ModelOutputTContr = TypeVar("ModelOutputTContr", bound=ModelOutput, contravariant=True)


class RoutineSuite(Generic[ModelTContr, ModelInputTContr, ModelOutputTContr]):
    def __init__(
        self,
        train_diagnostics_routine: TrainDiagnosticsRoutine[
            ModelTContr, ModelInputTContr, ModelOutputTContr
        ]
        | None = None,
        loader_routine: DataLoaderRoutine[ModelTContr, ModelInputTContr, ModelOutputTContr]
        | None = None,
        artifact_routine: ArtifactRoutine[ModelTContr, Any, Any, Any, Any] | None = None,
    ):
        self._train_diagnostics_routine = train_diagnostics_routine
        self._loader_routine = loader_routine
        self._artifact_routine = artifact_routine

    @property
    def scores(self) -> dict[str, Score]:
        scores: dict[str, Score] = {}
        if self._train_diagnostics_routine is not None:
            scores.update(self._train_diagnostics_routine.scores)
        if self._loader_routine is not None:
            scores.update(self._loader_routine.scores)
        if self._artifact_routine is not None:
            scores.update(self._artifact_routine.scores)
        return scores

    @property
    def arrays(self) -> dict[str, Array]:
        arrays: dict[str, Array] = {}
        if self._train_diagnostics_routine is not None:
            arrays.update(self._train_diagnostics_routine.arrays)
        if self._loader_routine is not None:
            arrays.update(self._loader_routine.arrays)
        if self._artifact_routine is not None:
            arrays.update(self._artifact_routine.arrays)
        return arrays

    @property
    def plots(self) -> dict[str, Plot]:
        plots: dict[str, Plot] = {}
        if self._train_diagnostics_routine is not None:
            plots.update(self._train_diagnostics_routine.plots)
        if self._loader_routine is not None:
            plots.update(self._loader_routine.plots)
        if self._artifact_routine is not None:
            plots.update(self._artifact_routine.plots)
        return plots

    @property
    def score_collections(self) -> dict[str, ScoreCollection]:
        score_collections: dict[str, ScoreCollection] = {}
        if self._train_diagnostics_routine is not None:
            score_collections.update(self._train_diagnostics_routine.score_collections)
        if self._loader_routine is not None:
            score_collections.update(self._loader_routine.score_collections)
        if self._artifact_routine is not None:
            score_collections.update(self._artifact_routine.score_collections)
        return score_collections

    @property
    def array_collections(self) -> dict[str, ArrayCollection]:
        array_collections: dict[str, ArrayCollection] = {}
        if self._train_diagnostics_routine is not None:
            array_collections.update(self._train_diagnostics_routine.array_collections)
        if self._loader_routine is not None:
            array_collections.update(self._loader_routine.array_collections)
        if self._artifact_routine is not None:
            array_collections.update(self._artifact_routine.array_collections)
        return array_collections

    @property
    def plot_collections(self) -> dict[str, PlotCollection]:
        plot_collections: dict[str, PlotCollection] = {}
        if self._train_diagnostics_routine is not None:
            plot_collections.update(self._train_diagnostics_routine.plot_collections)
        if self._loader_routine is not None:
            plot_collections.update(self._loader_routine.plot_collections)
        if self._artifact_routine is not None:
            plot_collections.update(self._artifact_routine.plot_collections)
        return plot_collections

    def attach_train_diagnostics_hooks(self, model: ModelTContr, n_epochs_elapsed: int):
        if self._train_diagnostics_routine is not None:
            self._train_diagnostics_routine.attach(model=model, n_epochs_elapsed=n_epochs_elapsed)

    def execute(self, model: ModelTContr, n_epochs_elapsed: int):
        resources = RoutineResources(model=model, n_epochs_elapsed=n_epochs_elapsed)
        if self._train_diagnostics_routine is not None:
            self._train_diagnostics_routine.execute(resources=resources)
        if self._loader_routine is not None:
            self._loader_routine.execute(resources=resources)
        if self._artifact_routine is not None:
            self._artifact_routine.execute(resources=resources)

    def clear_cache(self):
        if self._train_diagnostics_routine is not None:
            self._train_diagnostics_routine.clear_cache()
        if self._loader_routine is not None:
            self._loader_routine.clear_cache()
        if self._artifact_routine is not None:
            self._artifact_routine.clear_cache()
