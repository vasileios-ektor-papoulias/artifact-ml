from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, Generic, TypeVar

import pandas as pd
from artifact_core.spi.resources import ResourceSpecProtocol
from artifact_experiment.tracking import DataSplit
from artifact_experiment.tracking.spi import FileWriter, TrackingClient, TrackingQueue

from artifact_torch._base.components.routines.artifact import ArtifactRoutine, ArtifactRoutineData
from artifact_torch._base.components.routines.loader import DataLoaderRoutine
from artifact_torch._base.components.routines.train_diagnostics import TrainDiagnosticsRoutine
from artifact_torch._base.data.data_loader import DataLoader
from artifact_torch._base.model.base import Model
from artifact_torch._base.model.io import ModelInput, ModelOutput
from artifact_torch._base.trainer.trainer import Trainer

ModelTContr = TypeVar("ModelTContr", bound=Model[Any, Any], contravariant=True)
ModelInputTContr = TypeVar("ModelInputTContr", bound=ModelInput, contravariant=True)
ModelOutputTContr = TypeVar("ModelOutputTContr", bound=ModelOutput, contravariant=True)
ArtifactRoutineDataTContr = TypeVar(
    "ArtifactRoutineDataTContr", bound=ArtifactRoutineData, contravariant=True
)
ResourceSpecProtocolTContr = TypeVar(
    "ResourceSpecProtocolTContr", bound=ResourceSpecProtocol, contravariant=True
)
ExperimentT = TypeVar("ExperimentT", bound="Experiment")


class Experiment(
    ABC,
    Generic[
        ModelTContr,
        ModelInputTContr,
        ModelOutputTContr,
        ArtifactRoutineDataTContr,
        ResourceSpecProtocolTContr,
    ],
):
    def __init__(
        self, trainer: Trainer[ModelTContr, ModelInputTContr, ModelOutputTContr, Any, Any]
    ):
        self._trainer = trainer

    @classmethod
    def build(
        cls: type[ExperimentT],
        model: ModelTContr,
        data_loaders: Mapping[DataSplit, DataLoader[ModelInputTContr]],
        artifact_routine_data: Mapping[DataSplit, ArtifactRoutineDataTContr],
        artifact_routine_data_spec: ResourceSpecProtocolTContr | None = None,
        tracking_client: TrackingClient[Any] | None = None,
    ) -> ExperimentT:
        assert DataSplit.TRAIN in data_loaders, "Training data not provided."
        tracking_queue = cls._get_tracking_queue(tracking_client=tracking_client)
        file_writer = cls._get_file_writer(tracking_client=tracking_client)
        train_diagnostics_routine = cls._build_train_diagnostics_routine(
            tracking_queue=tracking_queue
        )
        loader_routine = cls._build_loader_routine(
            data_loaders=data_loaders, tracking_queue=tracking_queue
        )
        artifact_routine = cls._build_artifact_routine(
            data=artifact_routine_data,
            data_spec=artifact_routine_data_spec,
            tracking_queue=tracking_queue,
        )
        trainer = cls._build_trainer(
            model=model,
            train_loader=data_loaders[DataSplit.TRAIN],
            train_diagnostics_routine=train_diagnostics_routine,
            loader_routine=loader_routine,
            artifact_routine=artifact_routine,
            file_writer=file_writer,
        )
        experiment = cls(trainer=trainer)
        return experiment

    @property
    def epoch_scores(self) -> pd.DataFrame:
        return self._trainer.epoch_scores

    @classmethod
    @abstractmethod
    def _get_trainer(
        cls,
    ) -> type[Trainer[ModelTContr, ModelInputTContr, ModelOutputTContr, Any, Any]]: ...

    @classmethod
    @abstractmethod
    def _get_train_diagnostics_routine(
        cls,
    ) -> type[TrainDiagnosticsRoutine[ModelTContr, ModelInputTContr, ModelOutputTContr]] | None: ...

    @classmethod
    @abstractmethod
    def _get_loader_routine(
        cls,
    ) -> type[DataLoaderRoutine[ModelTContr, ModelInputTContr, ModelOutputTContr]] | None: ...

    @classmethod
    @abstractmethod
    def _get_artifact_routine(
        cls,
    ) -> (
        type[
            ArtifactRoutine[
                ModelTContr, ArtifactRoutineDataTContr, Any, Any, ResourceSpecProtocolTContr
            ]
        ]
        | None
    ): ...

    def run(self):
        self._trainer.train()

    @classmethod
    def _build_trainer(
        cls,
        model: ModelTContr,
        train_loader: DataLoader[ModelInputTContr],
        train_diagnostics_routine: TrainDiagnosticsRoutine[
            ModelTContr, ModelInputTContr, ModelOutputTContr
        ]
        | None,
        loader_routine: DataLoaderRoutine[ModelTContr, ModelInputTContr, ModelOutputTContr] | None,
        artifact_routine: ArtifactRoutine[
            ModelTContr, ArtifactRoutineDataTContr, Any, Any, ResourceSpecProtocolTContr
        ]
        | None,
        file_writer: FileWriter | None,
    ) -> Trainer[ModelTContr, ModelInputTContr, ModelOutputTContr, Any, Any]:
        trainer_class = cls._get_trainer()
        trainer = trainer_class.build(
            model=model,
            train_loader=train_loader,
            train_diagnostics_routine=train_diagnostics_routine,
            loader_routine=loader_routine,
            artifact_routine=artifact_routine,
            file_writer=file_writer,
        )
        return trainer

    @classmethod
    def _build_train_diagnostics_routine(
        cls, tracking_queue: TrackingQueue | None
    ) -> TrainDiagnosticsRoutine[ModelTContr, ModelInputTContr, ModelOutputTContr] | None:
        routine = None
        routine_class = cls._get_train_diagnostics_routine()
        if routine_class is not None:
            routine = routine_class.build(tracking_queue=tracking_queue)
        return routine

    @classmethod
    def _build_loader_routine(
        cls,
        data_loaders: Mapping[DataSplit, DataLoader[ModelInputTContr]],
        tracking_queue: TrackingQueue | None,
    ) -> DataLoaderRoutine[ModelTContr, ModelInputTContr, ModelOutputTContr] | None:
        routine = None
        routine_class = cls._get_loader_routine()
        if routine_class is not None:
            routine = routine_class.build(data_loaders=data_loaders, tracking_queue=tracking_queue)
        return routine

    @classmethod
    def _build_artifact_routine(
        cls,
        data: Mapping[DataSplit, ArtifactRoutineDataTContr],
        data_spec: ResourceSpecProtocolTContr | None,
        tracking_queue: TrackingQueue | None,
    ) -> (
        ArtifactRoutine[
            ModelTContr, ArtifactRoutineDataTContr, Any, Any, ResourceSpecProtocolTContr
        ]
        | None
    ):
        routine = None
        routine_class = cls._get_artifact_routine()
        if routine_class is not None and data_spec is not None:
            routine = routine_class.build(
                data=data, data_spec=data_spec, tracking_queue=tracking_queue
            )
        return routine

    @staticmethod
    def _get_tracking_queue(tracking_client: TrackingClient | None) -> TrackingQueue | None:
        return tracking_client.queue if tracking_client is not None else None

    @staticmethod
    def _get_file_writer(tracking_client: TrackingClient | None) -> FileWriter | None:
        return tracking_client.file_writer if tracking_client is not None else None
