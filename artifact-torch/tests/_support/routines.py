from collections.abc import Mapping, Sequence
from typing import Any

from artifact_core.table_comparison.spi import TableComparisonArtifactResources
from artifact_experiment.tracking import DataSplit
from artifact_torch.binary_classification import BinaryClassificationRoutine
from artifact_torch.multiclass_classification import (
    ClassificationParams,
    MulticlassClassificationRoutine,
)
from artifact_torch.nn import Model
from artifact_torch.nn.plans import BackwardHookPlan, ForwardHookPlan, ModelIOPlan
from artifact_torch.nn.routines import DataLoaderRoutine, TrainDiagnosticsRoutine
from artifact_torch.regression import RegressionParams, RegressionRoutine
from artifact_torch.table_comparison import TableComparisonRoutine, TableSynthesizer

from tests._support.artifact_plans import (
    AccuracyPlan,
    MeanJuxtapositionPlan,
    MulticlassAccuracyPlan,
    RegressionErrorPlan,
)
from tests._support.classifier import Threshold
from tests._support.models import LinearModel, PairInput, PairOutput
from tests._support.plans import EverySecondEpochLossPlan, GradientPlan, LossPlan, OutputPlan
from tests._support.synthesizer import RowCount


class FullTrainDiagnosticsRoutine(TrainDiagnosticsRoutine[LinearModel, PairInput, PairOutput]):
    @classmethod
    def _get_model_io_plan(cls) -> type[ModelIOPlan[PairInput, PairOutput]] | None:
        return LossPlan

    @classmethod
    def _get_forward_hook_plan(cls) -> type[ForwardHookPlan[LinearModel]] | None:
        return OutputPlan

    @classmethod
    def _get_backward_hook_plan(cls) -> type[BackwardHookPlan[LinearModel]] | None:
        return GradientPlan


class LossDiagnosticsRoutine(TrainDiagnosticsRoutine[Model[Any, Any], PairInput, PairOutput]):
    @classmethod
    def _get_model_io_plan(cls) -> type[ModelIOPlan[PairInput, PairOutput]] | None:
        return LossPlan

    @classmethod
    def _get_forward_hook_plan(cls) -> type[ForwardHookPlan[Model[Any, Any]]] | None:
        return None

    @classmethod
    def _get_backward_hook_plan(cls) -> type[BackwardHookPlan[Model[Any, Any]]] | None:
        return None


class EverySecondEpochDiagnosticsRoutine(LossDiagnosticsRoutine):
    @classmethod
    def _get_model_io_plan(cls) -> type[ModelIOPlan[PairInput, PairOutput]] | None:
        return EverySecondEpochLossPlan


class EmptyTrainDiagnosticsRoutine(LossDiagnosticsRoutine):
    @classmethod
    def _get_model_io_plan(cls) -> type[ModelIOPlan[PairInput, PairOutput]] | None:
        return None


class FullLoaderRoutine(DataLoaderRoutine[LinearModel, PairInput, PairOutput]):
    @classmethod
    def _get_model_io_plan(
        cls, data_split: DataSplit
    ) -> type[ModelIOPlan[PairInput, PairOutput]] | None:
        return LossPlan

    @classmethod
    def _get_forward_hook_plan(
        cls, data_split: DataSplit
    ) -> type[ForwardHookPlan[LinearModel]] | None:
        return OutputPlan


class ValidationLossRoutine(DataLoaderRoutine[Model[Any, Any], PairInput, PairOutput]):
    @classmethod
    def _get_model_io_plan(
        cls, data_split: DataSplit
    ) -> type[ModelIOPlan[PairInput, PairOutput]] | None:
        return LossPlan if data_split is DataSplit.VALIDATION else None

    @classmethod
    def _get_forward_hook_plan(
        cls, data_split: DataSplit
    ) -> type[ForwardHookPlan[Model[Any, Any]]] | None:
        return None


class EverySecondEpochLoaderRoutine(ValidationLossRoutine):
    @classmethod
    def _get_model_io_plan(
        cls, data_split: DataSplit
    ) -> type[ModelIOPlan[PairInput, PairOutput]] | None:
        return EverySecondEpochLossPlan


class JuxtapositionRoutine(TableComparisonRoutine[RowCount]):
    @classmethod
    def _get_period(cls, data_split: DataSplit) -> int | None:
        return 2 if data_split is DataSplit.VALIDATION else 1

    @classmethod
    def _get_artifact_plan(cls, data_split: DataSplit) -> type[MeanJuxtapositionPlan] | None:
        return MeanJuxtapositionPlan

    @classmethod
    def _get_generation_params(cls) -> RowCount:
        return RowCount(n_rows=3)


class RecordingJuxtapositionRoutine(JuxtapositionRoutine):
    _due_splits: Sequence[DataSplit] = ()
    _generated_splits: Sequence[DataSplit] = ()

    @property
    def due_splits(self) -> Sequence[DataSplit]:
        return self._due_splits

    @property
    def generated_splits(self) -> Sequence[DataSplit]:
        return self._generated_splits

    def _generate_artifact_resources(
        self,
        # The routine takes a synthesizer of any input and output.
        model: TableSynthesizer[Any, Any, RowCount],
        data_splits: Sequence[DataSplit],
    ) -> Mapping[DataSplit, TableComparisonArtifactResources]:
        resources = super()._generate_artifact_resources(model=model, data_splits=data_splits)
        self._due_splits = data_splits
        self._generated_splits = list(resources)
        return resources


class AccuracyRoutine(BinaryClassificationRoutine[Threshold, list[float]]):
    @classmethod
    def _get_period(cls, data_split: DataSplit) -> int | None:
        return 2 if data_split is DataSplit.VALIDATION else 1

    @classmethod
    def _get_artifact_plan(cls, data_split: DataSplit) -> type[AccuracyPlan] | None:
        return AccuracyPlan

    @classmethod
    def _get_classification_params(cls) -> Threshold:
        return Threshold(threshold=0.0)


class MulticlassAccuracyRoutine(
    MulticlassClassificationRoutine[ClassificationParams, list[list[float]]]
):
    @classmethod
    def _get_period(cls, data_split: DataSplit) -> int | None:
        return 2 if data_split is DataSplit.VALIDATION else 1

    @classmethod
    def _get_artifact_plan(cls, data_split: DataSplit) -> type[MulticlassAccuracyPlan] | None:
        return MulticlassAccuracyPlan

    @classmethod
    def _get_classification_params(cls) -> ClassificationParams:
        return ClassificationParams()


class RegressionErrorRoutine(RegressionRoutine[RegressionParams, list[float]]):
    @classmethod
    def _get_period(cls, data_split: DataSplit) -> int | None:
        return 2 if data_split is DataSplit.VALIDATION else 1

    @classmethod
    def _get_artifact_plan(cls, data_split: DataSplit) -> type[RegressionErrorPlan] | None:
        return RegressionErrorPlan

    @classmethod
    def _get_regression_params(cls) -> RegressionParams:
        return RegressionParams()
