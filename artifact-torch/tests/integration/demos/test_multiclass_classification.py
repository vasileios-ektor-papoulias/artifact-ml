from pathlib import Path

import pandas as pd
from artifact_experiment.tracking import DataSplit, FilesystemTrackingClient
from artifact_torch.multiclass_classification import ClassSpec
from demos.multiclass_classification.config import (
    DATASET_PATH,
    EXPERIMENT_ID,
    LABEL,
    LS_CLASS_NAMES,
    LS_FEATURES,
    LS_HIDDEN_SIZES,
)
from demos.multiclass_classification.data_utils import DemoDataUtils
from demos.multiclass_classification.experiment import ChestPainExperiment
from demos.multiclass_classification.model import MLPClassifier
from pytest_mock import MockerFixture

from tests._support.home import use_home


def test_run_valid(mocker: MockerFixture, tmp_path: Path) -> None:
    use_home(mocker=mocker, home=tmp_path)
    mocker.patch("demos.multiclass_classification.trainer.N_EPOCHS", 5)
    df = pd.read_csv(DATASET_PATH).head(200)
    class_spec = ClassSpec(class_names=LS_CLASS_NAMES, label_name=LABEL)
    split_to_df = {DataSplit.TRAIN: df.head(150), DataSplit.VALIDATION: df.tail(50)}
    tracking_client = FilesystemTrackingClient.build(experiment_id=EXPERIMENT_ID)
    experiment = ChestPainExperiment.build(
        model=MLPClassifier.build(
            class_spec=class_spec, n_features=len(LS_FEATURES), ls_hidden_sizes=LS_HIDDEN_SIZES
        ),
        data_loaders={
            split: DemoDataUtils.build_data_loader(df=df_split, class_spec=class_spec)
            for split, df_split in split_to_df.items()
        },
        artifact_routine_data={
            split: DemoDataUtils.build_artifact_routine_data(df=df_split, class_spec=class_spec)
            for split, df_split in split_to_df.items()
        },
        artifact_routine_data_spec=class_spec,
        tracking_client=tracking_client,
    )
    experiment.run()
    tracking_client.stop()
    assert experiment.epoch_scores["LOSS_VAL"].dropna().size == 1
    assert experiment.epoch_scores["ACCURACY_VAL"].dropna().size == 1
    assert list(tmp_path.glob(f"artifact_ml/{EXPERIMENT_ID}/*/artifacts/plots/*/*.png"))
