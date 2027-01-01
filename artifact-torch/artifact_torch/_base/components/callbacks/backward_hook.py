from abc import abstractmethod
from collections.abc import Sequence
from typing import Generic, TypeVar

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


class BackwardHookCallback(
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
        cls,
        module: nn.Module,
        grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> HookResultT | None: ...

    @classmethod
    @abstractmethod
    def _aggregate(cls, hook_results: dict[str, list[HookResultT]]) -> CacheDataTCov: ...

    @classmethod
    def _attach(
        cls, model: ModelTContr, sink: dict[str, list[HookResultT]], handles: list[RemovableHandle]
    ):
        def _wrapped_hook(
            module: nn.Module,
            grad_input: tuple[torch.Tensor | None, ...],
            grad_output: tuple[torch.Tensor | None, ...],
        ):
            hook_return_value = cls._hook(module, grad_input, grad_output)
            if hook_return_value is not None:
                module_name = f"{module.__class__.__name__}"
                if module_name not in sink:
                    sink[module_name] = []
                sink[module_name].append(hook_return_value)

        for module in cls._get_layers(model):
            handle = module.register_full_backward_hook(_wrapped_hook)  # type: ignore[reportArgumentType]
            handles.append(handle)


BackwardHookScoreCallback = BackwardHookCallback[ModelTContr, Score, dict[str, torch.Tensor]]

BackwardHookArrayCallback = BackwardHookCallback[ModelTContr, Array, dict[str, torch.Tensor]]


BackwardHookPlotCallback = BackwardHookCallback[ModelTContr, Plot, dict[str, torch.Tensor]]


BackwardHookScoreCollectionCallback = BackwardHookCallback[
    ModelTContr, ScoreCollection, dict[str, torch.Tensor]
]


BackwardHookArrayCollectionCallback = BackwardHookCallback[
    ModelTContr, ArrayCollection, dict[str, torch.Tensor]
]


BackwardHookPlotCollectionCallback = BackwardHookCallback[
    ModelTContr, PlotCollection, dict[str, torch.Tensor]
]
