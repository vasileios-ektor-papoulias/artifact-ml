from pathlib import Path

import pandas as pd
from artifact_core.table_comparison import TabularDataSpec
from artifact_experiment.tracking import DataSplit, FilesystemTrackingClient
from demos.table_comparison.config.constants import (
    EXPERIMENT_ID,
    LS_CAT_FEATURES,
    LS_CTS_FEATURES,
    N_BINS_CTS,
    TRAINING_DATASET_PATH,
)
from demos.table_comparison.data.utils import DemoDataUtils
from demos.table_comparison.experiment.experiment import DemoTabularSynthesisExperiment
from demos.table_comparison.libs.transformers.discretizer import Discretizer
from demos.table_comparison.libs.transformers.encoder import Encoder
from demos.table_comparison.model.synthesizer import TabularVAESynthesizer
from pytest_mock import MockerFixture

from tests._support.home import use_home


def test_run_valid(mocker: MockerFixture, tmp_path: Path) -> None:
    use_home(mocker=mocker, home=tmp_path)
    mocker.patch("demos.table_comparison.trainer.trainer.MAX_N_EPOCHS", 5)
    df_real = pd.read_csv(TRAINING_DATASET_PATH).head(200)
    raw_data_spec = TabularDataSpec.from_df(
        df=df_real, cts_features=LS_CTS_FEATURES, cat_features=LS_CAT_FEATURES
    )
    discretizer = Discretizer(n_bins=N_BINS_CTS, ls_cts_features=raw_data_spec.cts_features)
    discretizer.fit(df=df_real)
    df_discretized = discretizer.transform(df=df_real)
    encoder = Encoder()
    encoder.fit(df=df_discretized, ls_cat_features=list(df_discretized.columns))
    df_encoded = encoder.transform(df=df_discretized)
    encoded_data_spec = TabularDataSpec.from_df(
        df=df_encoded, cat_features=list(df_encoded.columns)
    )
    tracking_client = FilesystemTrackingClient.build(experiment_id=EXPERIMENT_ID)
    experiment = DemoTabularSynthesisExperiment.build(
        model=TabularVAESynthesizer.build(
            data_spec=encoded_data_spec, discretizer=discretizer, encoder=encoder
        ),
        data_loaders={
            DataSplit.TRAIN: DemoDataUtils.build_data_loader(
                df=df_real, discretizer=discretizer, encoder=encoder
            )
        },
        artifact_routine_data={
            DataSplit.TRAIN: DemoDataUtils.build_artifact_routine_data(df_real=df_real)
        },
        artifact_routine_data_spec=raw_data_spec,
        tracking_client=tracking_client,
    )
    experiment.run()
    tracking_client.stop()
    assert experiment.epoch_scores["LOSS_EPOCH"].dropna().index.tolist() == [4]
    assert experiment.epoch_scores["MEAN_JS_DISTANCE_TRAIN"].dropna().size == 1
    assert list(tmp_path.glob(f"artifact_ml/{EXPERIMENT_ID}/*/artifacts/plots/*/*.png"))
