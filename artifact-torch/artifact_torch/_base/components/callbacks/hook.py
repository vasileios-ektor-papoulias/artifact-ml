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
from artifact_experiment.tracking.spi import TrackingQueueWriter
from torch.utils.hooks import RemovableHandle

from artifact_torch._base.components.callbacks.periodic import PeriodicTrackingCallback
from artifact_torch._base.components.resources.hook import HookCallbackResources
from artifact_torch._base.model.base import Model

ModelTContr = TypeVar("ModelTContr", bound=Model, contravariant=True)
CacheDataTCov = TypeVar("CacheDataTCov", bound=ArtifactResult, covariant=True)
HookResultT = TypeVar("HookResultT")


class HookCallback(
    PeriodicTrackingCallback[HookCallbackResources[ModelTContr], CacheDataTCov],
    Generic[ModelTContr, CacheDataTCov, HookResultT],
):
    def __init__(self, period: int, writer: TrackingQueueWriter[CacheDataTCov] | None = None):
        base_key = self._get_base_key()
        super().__init__(base_key=base_key, period=period, writer=writer)
        self._hook_results: dict[str, list[HookResultT]] = {}
        self._handles: list[RemovableHandle] = []

    @classmethod
    @abstractmethod
    def _get_base_key(cls) -> str: ...

    @classmethod
    @abstractmethod
    def _get_layers(cls, model: ModelTContr) -> Sequence[nn.Module]: ...

    @classmethod
    @abstractmethod
    def _attach(
        cls, model: ModelTContr, sink: dict[str, list[HookResultT]], handles: list[RemovableHandle]
    ): ...

    @classmethod
    @abstractmethod
    def _aggregate(cls, hook_results: dict[str, list[HookResultT]]) -> CacheDataTCov: ...

    def attach(self, resources: HookCallbackResources[ModelTContr]) -> bool:
        if self._should_trigger(step=resources.step):
            self._attach(model=resources.model, sink=self._hook_results, handles=self._handles)
            return True
        else:
            return False

    def _compute(self, resources: HookCallbackResources[ModelTContr]) -> CacheDataTCov:
        _ = resources
        result = self._aggregate(hook_results=self._hook_results)
        self._hook_results.clear()
        self._detach()
        return result

    @classmethod
    def _get_layer_names(cls, model: ModelTContr) -> dict[nn.Module, str]:
        names = {module: name for name, module in model.named_modules()}
        return {
            layer: names.get(layer) or layer.__class__.__name__ for layer in cls._get_layers(model)
        }

    def _detach(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()


HookScoreCallback = HookCallback[ModelTContr, Score, dict[str, torch.Tensor]]

HookArrayCallback = HookCallback[ModelTContr, Array, dict[str, torch.Tensor]]


HookPlotCallback = HookCallback[ModelTContr, Plot, dict[str, torch.Tensor]]


HookScoreCollectionCallback = HookCallback[ModelTContr, ScoreCollection, dict[str, torch.Tensor]]


HookArrayCollectionCallback = HookCallback[ModelTContr, ArrayCollection, dict[str, torch.Tensor]]


HookPlotCollectionCallback = HookCallback[ModelTContr, PlotCollection, dict[str, torch.Tensor]]
