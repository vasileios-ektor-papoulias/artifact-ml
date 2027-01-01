import numpy as np
import pandas as pd
from artifact_core.table_comparison import TabularDataSpec
from artifact_experiment.tracking import DataSplit
from artifact_torch._base.components.routines.routine import RoutineResources
from artifact_torch.table_comparison import TableComparisonRoutineData

from tests._support.routines import JuxtapositionRoutine
from tests._support.synthesizer import ConstantSynthesizer


def test_execute_valid() -> None:
    df_real = pd.DataFrame({"value": [0.0, 1.0, 2.0]})
    routine = JuxtapositionRoutine.build(
        data={DataSplit.TRAIN: TableComparisonRoutineData(df_real=df_real)},
        data_spec=TabularDataSpec.from_df(df=df_real),
    )
    routine.execute(
        resources=RoutineResources(model=ConstantSynthesizer(constant=5.0), n_epochs_elapsed=1)
    )
    means = routine.array_collections["MEAN_JUXTAPOSITION_TRAIN"]
    np.testing.assert_allclose(means["value"], [1.0, 6.0])
