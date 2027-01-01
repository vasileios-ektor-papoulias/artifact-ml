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
from torch.utils.hooks import RemovableHandle

from artifact_torch._base.components.callbacks.hook import HookCallback
from artifact_torch._base.model.base import Model

ModelTContr = TypeVar("ModelTContr", bound=Model, contravariant=True)
CacheDataTCov = TypeVar("CacheDataTCov", bound=ArtifactResult, covariant=True)
HookResultT = TypeVar("HookResultT")


class ForwardHookCallback(
    HookCallback[ModelTContr, CacheDataTCov, HookResultT],
    Generic[ModelTContr, CacheDataTCov, HookResultT],
):
    @classmethod
    @abstractmethod
    def _get_base_key(cls) -> str: ...

    @classmethod
    @abstractmethod
    def _get_layers(cls, model: ModelTContr) -> Sequence[nn.Module]: ...

    @classmethod
    @abstractmethod
    def _hook(
        cls, module: nn.Module, inputs: tuple[Any, ...], output: Any
    ) -> HookResultT | None: ...

    @classmethod
    @abstractmethod
    def _aggregate(cls, hook_results: dict[str, list[HookResultT]]) -> CacheDataTCov: ...

    @classmethod
    def _attach(
        cls, model: ModelTContr, sink: dict[str, list[HookResultT]], handles: list[RemovableHandle]
    ):
        def _wrapped_hook(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            hook_return_value = cls._hook(module, inputs, output)
            if hook_return_value is not None:
                module_name = f"{module.__class__.__name__}"
                if module_name not in sink:
                    sink[module_name] = []
                sink[module_name].append(hook_return_value)

        for module in cls._get_layers(model):
            handles.append(module.register_forward_hook(_wrapped_hook))


ForwardHookScoreCallback = ForwardHookCallback[ModelTContr, Score, dict[str, torch.Tensor]]

ForwardHookArrayCallback = ForwardHookCallback[ModelTContr, Array, dict[str, torch.Tensor]]


ForwardHookPlotCallback = ForwardHookCallback[ModelTContr, Plot, dict[str, torch.Tensor]]


ForwardHookScoreCollectionCallback = ForwardHookCallback[
    ModelTContr, ScoreCollection, dict[str, torch.Tensor]
]


ForwardHookArrayCollectionCallback = ForwardHookCallback[
    ModelTContr, ArrayCollection, dict[str, torch.Tensor]
]


ForwardHookPlotCollectionCallback = ForwardHookCallback[
    ModelTContr, PlotCollection, dict[str, torch.Tensor]
]
