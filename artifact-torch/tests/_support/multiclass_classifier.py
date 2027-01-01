from collections.abc import Hashable

import torch
from artifact_core.typing import ClassDistribution
from artifact_torch.multiclass_classification import (
    ClassificationParams,
    ClassSpec,
    MulticlassClassificationResults,
    MulticlassClassifier,
    MulticlassClassStore,
)

from tests._support.models import LinearModel, PairInput, PairOutput

CLASS_SPEC = ClassSpec(class_names=["a", "b", "c"], label_name="label")


def build_class_store(class_names: list[str]) -> MulticlassClassStore:
    return MulticlassClassStore.from_class_names_and_spec(
        class_spec=CLASS_SPEC, id_to_class=dict(enumerate(class_names))
    )


class ArgmaxClassifier(
    MulticlassClassifier[PairInput, PairOutput, ClassificationParams, list[list[float]]]
):
    def __init__(self, weight: float = 1.0):
        super().__init__()
        self._model = LinearModel(weight=weight)

    def forward(self, model_input: PairInput, *args, **kwargs) -> PairOutput:
        return self._model(model_input)

    def classify(
        self, data: list[list[float]], params: ClassificationParams
    ) -> MulticlassClassificationResults:
        t_logits = self._model.get_weight() * torch.tensor(data)
        t_probs = torch.softmax(t_logits, dim=-1)
        id_to_probs: dict[Hashable, ClassDistribution] = dict(enumerate(t_probs.numpy()))
        id_to_class: dict[Hashable, str] = {
            idx: CLASS_SPEC.class_names[int(class_idx)]
            for idx, class_idx in enumerate(t_logits.argmax(dim=-1))
        }
        return MulticlassClassificationResults.from_spec(
            class_spec=CLASS_SPEC, id_to_class=id_to_class, id_to_probs=id_to_probs
        )
