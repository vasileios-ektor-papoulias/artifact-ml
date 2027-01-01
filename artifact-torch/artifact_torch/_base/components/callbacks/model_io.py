from abc import abstractmethod
from collections.abc import Sequence
from typing import Any, Generic, TypeVar

import torch
import torch.nn as nn
from artifact_core.typing import (
    Array,
    ArrayCollection,
    ArtifactResult,
    Plot,
    PlotCollection,
    Score,
    ScoreCollection,
)

from artifact_torch._base.components.callbacks.forward_hook import ForwardHookCallback
from artifact_torch._base.model.base import Model
from artifact_torch._base.model.io import ModelInput, ModelOutput

ModelInputTContr = TypeVar("ModelInputTContr", bound=ModelInput, contravariant=True)
ModelOutputTContr = TypeVar("ModelOutputTContr", bound=ModelOutput, contravariant=True)
CacheDataT = TypeVar("CacheDataT", bound=ArtifactResult, covariant=True)
BatchResultT = TypeVar("BatchResultT")


class ModelIOCallback(
    ForwardHookCallback[Model[Any, ModelOutputTContr], CacheDataT, BatchResultT],
    Generic[ModelInputTContr, ModelOutputTContr, CacheDataT, BatchResultT],
):
    @classmethod
    @abstractmethod
    def _get_base_key(cls) -> str: ...

    @classmethod
    @abstractmethod
    def _compute_on_batch(
        cls, model_input: ModelInputTContr, model_output: ModelOutputTContr
    ) -> BatchResultT: ...

    @classmethod
    @abstractmethod
    def _aggregate_batch_results(cls, ls_batch_results: list[BatchResultT]) -> CacheDataT: ...

    @classmethod
    def _get_layers(cls, model: Model[ModelInputTContr, ModelOutputTContr]) -> Sequence[nn.Module]:
        return [model]

    @classmethod
    def _hook(cls, module: nn.Module, inputs: tuple[Any, ...], output: Any) -> BatchResultT | None:
        _ = module
        return cls._compute_on_batch(model_input=inputs[0], model_output=output)

    @classmethod
    def _aggregate(cls, hook_results: dict[str, list[BatchResultT]]) -> CacheDataT:
        ls_batch_results = next(iter(hook_results.values()), [])
        return cls._aggregate_batch_results(ls_batch_results=ls_batch_results)


ModelIOScoreCallback = ModelIOCallback[
    ModelInputTContr, ModelOutputTContr, Score, dict[str, torch.Tensor]
]


ModelIOArrayCallback = ModelIOCallback[
    ModelInputTContr, ModelOutputTContr, Array, dict[str, torch.Tensor]
]


ModelIOPlotCallback = ModelIOCallback[
    ModelInputTContr, ModelOutputTContr, Plot, dict[str, torch.Tensor]
]


ModelIOScoreCollectionCallback = ModelIOCallback[
    ModelInputTContr, ModelOutputTContr, ScoreCollection, dict[str, torch.Tensor]
]


ModelIOArrayCollectionCallback = ModelIOCallback[
    ModelInputTContr, ModelOutputTContr, ArrayCollection, dict[str, torch.Tensor]
]


ModelIOPlotCollectionCallback = ModelIOCallback[
    ModelInputTContr, ModelOutputTContr, PlotCollection, dict[str, torch.Tensor]
]
