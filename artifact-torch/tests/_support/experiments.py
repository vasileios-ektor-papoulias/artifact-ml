from artifact_torch.binary_classification import BinaryClassificationExperiment
from artifact_torch.multiclass_classification import (
    ClassificationParams,
    MulticlassClassificationExperiment,
)
from artifact_torch.regression import RegressionExperiment, RegressionParams
from artifact_torch.table_comparison import TabularSynthesisExperiment

from tests._support.classifier import Threshold, ThresholdClassifier
from tests._support.models import PairInput, PairOutput
from tests._support.multiclass_classifier import ArgmaxClassifier
from tests._support.regressor import ScalingRegressor
from tests._support.routines import (
    AccuracyRoutine,
    JuxtapositionRoutine,
    LossDiagnosticsRoutine,
    MulticlassAccuracyRoutine,
    RegressionErrorRoutine,
    ValidationLossRoutine,
)
from tests._support.synthesizer import ConstantSynthesizer, RowCount
from tests._support.trainers import FullTrainer, TwoEpochTrainer


class SynthesisExperiment(
    TabularSynthesisExperiment[ConstantSynthesizer, PairInput, PairOutput, RowCount]
):
    @classmethod
    def _get_trainer(cls) -> type[TwoEpochTrainer]:
        return FullTrainer

    @classmethod
    def _get_train_diagnostics_routine(cls) -> type[LossDiagnosticsRoutine] | None:
        return LossDiagnosticsRoutine

    @classmethod
    def _get_loader_routine(cls) -> type[ValidationLossRoutine] | None:
        return ValidationLossRoutine

    @classmethod
    def _get_artifact_routine(cls) -> type[JuxtapositionRoutine] | None:
        return JuxtapositionRoutine


class BareSynthesisExperiment(SynthesisExperiment):
    @classmethod
    def _get_trainer(cls) -> type[TwoEpochTrainer]:
        return TwoEpochTrainer

    @classmethod
    def _get_train_diagnostics_routine(cls) -> type[LossDiagnosticsRoutine] | None:
        return None

    @classmethod
    def _get_loader_routine(cls) -> type[ValidationLossRoutine] | None:
        return None

    @classmethod
    def _get_artifact_routine(cls) -> type[JuxtapositionRoutine] | None:
        return None


class ClassificationExperiment(
    BinaryClassificationExperiment[
        ThresholdClassifier, PairInput, PairOutput, Threshold, list[float]
    ]
):
    @classmethod
    def _get_trainer(cls) -> type[FullTrainer]:
        return FullTrainer

    @classmethod
    def _get_train_diagnostics_routine(cls) -> type[LossDiagnosticsRoutine] | None:
        return LossDiagnosticsRoutine

    @classmethod
    def _get_loader_routine(cls) -> type[ValidationLossRoutine] | None:
        return ValidationLossRoutine

    @classmethod
    def _get_artifact_routine(cls) -> type[AccuracyRoutine] | None:
        return AccuracyRoutine


class MulticlassExperiment(
    MulticlassClassificationExperiment[
        ArgmaxClassifier, PairInput, PairOutput, ClassificationParams, list[list[float]]
    ]
):
    @classmethod
    def _get_trainer(cls) -> type[FullTrainer]:
        return FullTrainer

    @classmethod
    def _get_train_diagnostics_routine(cls) -> type[LossDiagnosticsRoutine] | None:
        return LossDiagnosticsRoutine

    @classmethod
    def _get_loader_routine(cls) -> type[ValidationLossRoutine] | None:
        return ValidationLossRoutine

    @classmethod
    def _get_artifact_routine(cls) -> type[MulticlassAccuracyRoutine] | None:
        return MulticlassAccuracyRoutine


class RegressionErrorExperiment(
    RegressionExperiment[ScalingRegressor, PairInput, PairOutput, RegressionParams, list[float]]
):
    @classmethod
    def _get_trainer(cls) -> type[FullTrainer]:
        return FullTrainer

    @classmethod
    def _get_train_diagnostics_routine(cls) -> type[LossDiagnosticsRoutine] | None:
        return LossDiagnosticsRoutine

    @classmethod
    def _get_loader_routine(cls) -> type[ValidationLossRoutine] | None:
        return ValidationLossRoutine

    @classmethod
    def _get_artifact_routine(cls) -> type[RegressionErrorRoutine] | None:
        return RegressionErrorRoutine
