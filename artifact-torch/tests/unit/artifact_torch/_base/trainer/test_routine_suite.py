import pandas as pd
import pytest
from artifact_core.table_comparison import TabularDataSpec
from artifact_experiment.tracking import DataSplit
from artifact_torch._base.trainer.routine_suite import RoutineSuite
from artifact_torch.table_comparison import TableComparisonRoutineData

from tests._support.data import build_batch, build_loader
from tests._support.models import PairInput, PairOutput
from tests._support.routines import (
    JuxtapositionRoutine,
    LossDiagnosticsRoutine,
    ValidationLossRoutine,
)
from tests._support.synthesizer import ConstantSynthesizer

MODALITIES = [
    "scores",
    "arrays",
    "plots",
    "score_collections",
    "array_collections",
    "plot_collections",
]


def test_execute_valid() -> None:
    model = ConstantSynthesizer(constant=1.0)
    df_real = pd.DataFrame({"value": [0.0, 1.0, 2.0]})
    suite = RoutineSuite[ConstantSynthesizer, PairInput, PairOutput](
        train_diagnostics_routine=LossDiagnosticsRoutine.build(),
        loader_routine=ValidationLossRoutine.build(
            data_loaders={DataSplit.VALIDATION: build_loader(features=[0.0], targets=[3.0])}
        ),
        artifact_routine=JuxtapositionRoutine.build(
            data={DataSplit.TRAIN: TableComparisonRoutineData(df_real=df_real)},
            data_spec=TabularDataSpec.from_df(df=df_real),
        ),
    )
    suite.attach_train_diagnostics_hooks(model=model, n_epochs_elapsed=0)
    model(build_batch(features=[0.0], targets=[2.0]))
    suite.execute(model=model, n_epochs_elapsed=1)
    assert set(suite.scores) == {"LOSS_EPOCH", "LOSS_VAL", "MEAN_JS_DISTANCE_TRAIN"}
    assert suite.scores["LOSS_EPOCH"] == pytest.approx(1.0)
    assert suite.scores["LOSS_VAL"] == pytest.approx(4.0)
    assert list(suite.array_collections) == ["MEAN_JUXTAPOSITION_TRAIN"]
    assert suite.arrays == suite.plots == suite.score_collections == suite.plot_collections == {}
    suite.clear_cache()
    assert [getattr(suite, modality) for modality in MODALITIES] == [{}] * len(MODALITIES)


def test_execute_valid_without_routines() -> None:
    model = ConstantSynthesizer()
    suite = RoutineSuite[ConstantSynthesizer, PairInput, PairOutput]()
    suite.attach_train_diagnostics_hooks(model=model, n_epochs_elapsed=0)
    suite.execute(model=model, n_epochs_elapsed=1)
    suite.clear_cache()
    assert [getattr(suite, modality) for modality in MODALITIES] == [{}] * len(MODALITIES)
