from collections.abc import Hashable

from artifact_core.binary_classification import BinaryClassSpec
from artifact_torch.binary_classification import (
    BinaryClassificationResults,
    BinaryClassifier,
    BinaryClassStore,
    ClassificationParams,
)
from torch import nn

from tests._support.models import LinearModel, PairInput, PairOutput

CLASS_SPEC = BinaryClassSpec(class_names=["no", "yes"], positive_class="yes", label_name="label")


def build_class_store(class_names: list[str]) -> BinaryClassStore:
    return BinaryClassStore.from_class_names_and_spec(
        class_spec=CLASS_SPEC, id_to_class=dict(enumerate(class_names))
    )


class Threshold(ClassificationParams):
    threshold: float


class ThresholdClassifier(BinaryClassifier[PairInput, PairOutput, Threshold, list[float]]):
    def __init__(self, weight: float = 1.0):
        super().__init__()
        self._model = LinearModel(weight=weight)

    def forward(self, model_input: PairInput, *args, **kwargs) -> PairOutput:
        return self._model(model_input)

    def classify(self, data: list[float], params: Threshold) -> BinaryClassificationResults:
        weight = self._model.get_weight()
        id_to_prob_pos: dict[Hashable, float] = {
            idx: nn.functional.sigmoid(self._model.linear.weight.detach() * value).item()
            for idx, value in enumerate(data)
        }
        id_to_class: dict[Hashable, str] = {
            idx: "yes" if weight * value >= params["threshold"] else "no"
            for idx, value in enumerate(data)
        }
        return BinaryClassificationResults.from_spec(
            class_spec=CLASS_SPEC, id_to_class=id_to_class, id_to_prob_pos=id_to_prob_pos
        )
