import pandas as pd
import torch
from artifact_torch.binary_classification import BinaryClassSpec
from demos.binary_classification.config.constants import (
    LABEL_FEATURE,
    LS_CLASS_NAMES,
    LS_FEATURES,
    POSITIVE_CLASS_NAME,
    TRAINING_DATASET_PATH,
)
from demos.binary_classification.contracts.model import MLPClassificationParams
from demos.binary_classification.model.classifier import MLPClassifier
from demos.binary_classification.model.mlp_predictor import MLPPredictor
from pytest_mock import MockerFixture


def test_classify_valid(mocker: MockerFixture) -> None:
    compute_logits = mocker.patch.object(
        target=MLPPredictor,
        attribute="forward",
        return_value=torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
    )
    model = MLPClassifier.build(
        class_spec=BinaryClassSpec(
            class_names=LS_CLASS_NAMES, positive_class=POSITIVE_CLASS_NAME, label_name=LABEL_FEATURE
        ),
        ls_features=LS_FEATURES,
    )
    # Every machine has the meta device, whose tensors have a shape but no values.
    model.device = torch.device("meta")
    results = model.classify(
        data=pd.read_csv(TRAINING_DATASET_PATH).head(2),
        params=MLPClassificationParams(threshold=0.5),
    )
    compute_logits.assert_called_once()
    t_features = compute_logits.call_args.args[0]
    assert t_features.device == model.device
    assert t_features.shape == (2, len(LS_FEATURES))
    assert list(results.id_to_predicted_class.values()) == ["1", "0"]
