from pathlib import Path

import pandas as pd
from artifact_experiment.tracking import DataSplit, FilesystemTrackingClient
from artifact_torch.binary_classification import BinaryClassSpec
from demos.binary_classification.config.constants import (
    EXPERIMENT_ID,
    LABEL_FEATURE,
    LS_CLASS_NAMES,
    LS_FEATURES,
    POSITIVE_CLASS_NAME,
    TRAINING_DATASET_PATH,
)
from demos.binary_classification.data.utils import DemoDataUtils
from demos.binary_classification.experiment.experiment import DemoBinaryClassificationExperiment
from demos.binary_classification.model.classifier import MLPClassifier
from pytest_mock import MockerFixture

from tests._support.home import use_home


def test_run_valid(mocker: MockerFixture, tmp_path: Path) -> None:
    use_home(mocker=mocker, home=tmp_path)
    mocker.patch("demos.binary_classification.trainer.trainer.MAX_N_EPOCHS", 5)
    df = pd.read_csv(TRAINING_DATASET_PATH).head(200)
    class_spec = BinaryClassSpec(
        class_names=LS_CLASS_NAMES, positive_class=POSITIVE_CLASS_NAME, label_name=LABEL_FEATURE
    )
    tracking_client = FilesystemTrackingClient.build(experiment_id=EXPERIMENT_ID)
    experiment = DemoBinaryClassificationExperiment.build(
        model=MLPClassifier.build(class_spec=class_spec, ls_features=LS_FEATURES),
        data_loaders={
            DataSplit.TRAIN: DemoDataUtils.build_data_loader(
                df=df.head(150), class_spec=class_spec
            ),
            DataSplit.VALIDATION: DemoDataUtils.build_data_loader(
                df=df.tail(50), class_spec=class_spec
            ),
        },
        artifact_routine_data={
            DataSplit.TRAIN: DemoDataUtils.build_artifact_routine_data(
                df=df.head(150), class_spec=class_spec
            ),
            DataSplit.VALIDATION: DemoDataUtils.build_artifact_routine_data(
                df=df.tail(50), class_spec=class_spec
            ),
        },
        artifact_routine_data_spec=class_spec,
        tracking_client=tracking_client,
    )
    experiment.run()
    tracking_client.stop()
    assert experiment.epoch_scores["LOSS_EPOCH"].notna().all()
    assert experiment.epoch_scores["LOSS_VAL"].dropna().size == 1
    assert list(tmp_path.glob(f"artifact_ml/{EXPERIMENT_ID}/*/artifacts/plots/*/*.png"))
