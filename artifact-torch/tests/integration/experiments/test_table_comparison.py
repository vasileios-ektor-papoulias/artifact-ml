from pathlib import Path

import pandas as pd
import pytest
from artifact_core.table_comparison import TabularDataSpec
from artifact_experiment.tracking import DataSplit, InMemoryTrackingClient
from artifact_torch.table_comparison import TableComparisonRoutineData

from tests._support.data import build_loader
from tests._support.experiments import SynthesisExperiment
from tests._support.synthesizer import ConstantSynthesizer


def test_run_valid() -> None:
    df_real = pd.DataFrame({"value": [0.0, 1.0, 2.0]})
    client = InMemoryTrackingClient.build(experiment_id="experiment", run_id="run")
    experiment = SynthesisExperiment.build(
        model=ConstantSynthesizer(constant=0.0),
        data_loaders={
            DataSplit.TRAIN: build_loader(features=[0.0], targets=[1.0]),
            DataSplit.VALIDATION: build_loader(features=[0.0], targets=[2.0]),
        },
        artifact_routine_data={
            DataSplit.VALIDATION: TableComparisonRoutineData(df_real=df_real),
        },
        artifact_routine_data_spec=TabularDataSpec.from_df(df=df_real),
        tracking_client=client,
    )
    experiment.run()
    client.stop()
    scores = experiment.epoch_scores
    assert set(scores.columns) == {
        "LOSS_EPOCH",
        "LOSS_VAL",
        "MEAN_JS_DISTANCE_VAL",
    }
    assert scores["LOSS_EPOCH"].tolist() == pytest.approx([1.0, 0.64])
    assert scores["MEAN_JS_DISTANCE_VAL"].isna().tolist() == [True, False]
    root = "experiment/run"
    assert client.run.scores[f"{root}/scores/LOSS_EPOCH/1"] == pytest.approx(1.0)
    assert client.run.scores[f"{root}/scores/LOSS_EPOCH/2"] == pytest.approx(0.64)
    assert client.run.scores[f"{root}/scores/LOSS_VAL/2"] == scores["LOSS_VAL"].iloc[-1]
    assert client.run.n_scores == 5
    assert client.run.n_array_collections == 1
    filenames = [Path(file.path_source).name for file in client.run.ls_files]
    assert any(filename.startswith("EPOCH_2") for filename in filenames)
