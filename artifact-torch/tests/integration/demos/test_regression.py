from pathlib import Path

import pandas as pd
from artifact_experiment.tracking import DataSplit, FilesystemTrackingClient
from artifact_torch.regression import TargetSpec
from demos.regression.config import (
    DATASET_PATH,
    EXPERIMENT_ID,
    LS_FEATURES,
    LS_HIDDEN_SIZES,
    TARGET,
)
from demos.regression.data_utils import DemoDataUtils
from demos.regression.experiment import HeartRateExperiment
from demos.regression.model import MLPRegressor
from pytest_mock import MockerFixture

from tests._support.home import use_home


def test_run_valid(mocker: MockerFixture, tmp_path: Path) -> None:
    use_home(mocker=mocker, home=tmp_path)
    mocker.patch("demos.regression.trainer.N_EPOCHS", 5)
    df = pd.read_csv(DATASET_PATH).head(200)
    target_spec = TargetSpec(target_name=TARGET)
    df_train = df.head(150)
    split_to_df = {DataSplit.TRAIN: df_train, DataSplit.VALIDATION: df.tail(50)}
    tracking_client = FilesystemTrackingClient.build(experiment_id=EXPERIMENT_ID)
    experiment = HeartRateExperiment.build(
        model=MLPRegressor.build(
            target_spec=target_spec,
            n_features=len(LS_FEATURES),
            ls_hidden_sizes=LS_HIDDEN_SIZES,
            sr_train_targets=df_train[TARGET],
        ),
        data_loaders={
            split: DemoDataUtils.build_data_loader(df=df_split)
            for split, df_split in split_to_df.items()
        },
        artifact_routine_data={
            split: DemoDataUtils.build_artifact_routine_data(df=df_split, target_spec=target_spec)
            for split, df_split in split_to_df.items()
        },
        artifact_routine_data_spec=target_spec,
        tracking_client=tracking_client,
    )
    experiment.run()
    tracking_client.stop()
    assert experiment.epoch_scores["LOSS_VAL"].dropna().size == 1
    assert experiment.epoch_scores["MAE_VAL"].dropna().size == 1
    assert list(tmp_path.glob(f"artifact_ml/{EXPERIMENT_ID}/*/artifacts/plots/*/*.png"))
