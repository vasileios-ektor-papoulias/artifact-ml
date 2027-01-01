import numpy as np
import pandas as pd
from artifact_core.table_comparison import TabularDataSpec
from artifact_experiment.tracking import DataSplit
from artifact_torch._base.components.routines.routine import RoutineResources
from artifact_torch.table_comparison import TableComparisonRoutineData
from pytest_mock import MockerFixture

from tests._support.routines import JuxtapositionRoutine
from tests._support.synthesizer import ConstantSynthesizer


def test_execute_valid(mocker: MockerFixture) -> None:
    df_train = pd.DataFrame({"value": [0.0, 1.0, 2.0]})
    df_validation = pd.DataFrame({"value": [2.0, 3.0, 4.0]})
    model = ConstantSynthesizer(constant=5.0)
    generate = mocker.spy(obj=model, name="generate")
    routine = JuxtapositionRoutine.build(
        data={
            DataSplit.TRAIN: TableComparisonRoutineData(df_real=df_train),
            DataSplit.VALIDATION: TableComparisonRoutineData(df_real=df_validation),
        },
        data_spec=TabularDataSpec.from_df(df=df_train),
    )
    routine.execute(resources=RoutineResources(model=model, n_epochs_elapsed=2))
    means_train = routine.array_collections["MEAN_JUXTAPOSITION_TRAIN"]
    means_validation = routine.array_collections["MEAN_JUXTAPOSITION_VAL"]
    np.testing.assert_allclose(means_train["value"], [1.0, 6.0])
    np.testing.assert_allclose(means_validation["value"], [3.0, 6.0])
    generate.assert_called_once()
