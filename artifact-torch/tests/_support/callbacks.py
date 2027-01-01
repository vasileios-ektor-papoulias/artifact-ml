from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from artifact_torch.nn.callbacks import (
    BackwardHookScoreCallback,
    BackwardHookScoreCollectionCallback,
    ForwardHookArrayCallback,
    ForwardHookArrayCollectionCallback,
    ForwardHookPlotCallback,
    ForwardHookPlotCollectionCallback,
    ForwardHookScoreCallback,
    ForwardHookScoreCollectionCallback,
    ModelIOArrayCallback,
    ModelIOArrayCollectionCallback,
    ModelIOPlotCallback,
    ModelIOPlotCollectionCallback,
    ModelIOScoreCallback,
    ModelIOScoreCollectionCallback,
)
from matplotlib.figure import Figure
from torch import nn

from tests._support.models import LinearModel, PairInput, PairOutput, TwoLayerModel

HookResults = dict[str, list[dict[str, torch.Tensor]]]


def concatenate_outputs(hook_results: HookResults) -> torch.Tensor:
    return concatenate_batches(
        batches=[result for results in hook_results.values() for result in results]
    )


def concatenate_batches(batches: list[dict[str, torch.Tensor]]) -> torch.Tensor:
    return torch.cat([batch["t_out"].reshape(-1) for batch in batches])


class _LinearLayerHook:
    @classmethod
    def _get_layers(cls, model: LinearModel) -> Sequence[nn.Module]:
        return [model.linear]

    @classmethod
    def _hook(
        cls, module: nn.Module, inputs: tuple[Any, ...], output: Any
    ) -> dict[str, torch.Tensor] | None:
        return {"t_out": output.detach()}


class OutputMean(_LinearLayerHook, ForwardHookScoreCallback[LinearModel]):
    @classmethod
    def _get_base_key(cls) -> str:
        return "OUTPUT_MEAN"

    @classmethod
    def _aggregate(cls, hook_results: HookResults) -> float:
        return concatenate_outputs(hook_results=hook_results).mean().item()


class OutputArray(_LinearLayerHook, ForwardHookArrayCallback[LinearModel]):
    @classmethod
    def _get_base_key(cls) -> str:
        return "OUTPUT_ARRAY"

    @classmethod
    def _aggregate(cls, hook_results: HookResults) -> np.ndarray:
        return concatenate_outputs(hook_results=hook_results).numpy()


class OutputPlot(_LinearLayerHook, ForwardHookPlotCallback[LinearModel]):
    @classmethod
    def _get_base_key(cls) -> str:
        return "OUTPUT_PLOT"

    @classmethod
    def _aggregate(cls, hook_results: HookResults) -> Figure:
        return Figure()


class OutputRange(_LinearLayerHook, ForwardHookScoreCollectionCallback[LinearModel]):
    @classmethod
    def _get_base_key(cls) -> str:
        return "OUTPUT_RANGE"

    @classmethod
    def _aggregate(cls, hook_results: HookResults) -> dict[str, float]:
        t_out = concatenate_outputs(hook_results=hook_results)
        return {"min": t_out.min().item(), "max": t_out.max().item()}


class OutputArrays(_LinearLayerHook, ForwardHookArrayCollectionCallback[LinearModel]):
    @classmethod
    def _get_base_key(cls) -> str:
        return "OUTPUT_ARRAYS"

    @classmethod
    def _aggregate(cls, hook_results: HookResults) -> dict[str, np.ndarray]:
        return {"linear": concatenate_outputs(hook_results=hook_results).numpy()}


class OutputPlots(_LinearLayerHook, ForwardHookPlotCollectionCallback[LinearModel]):
    @classmethod
    def _get_base_key(cls) -> str:
        return "OUTPUT_PLOTS"

    @classmethod
    def _aggregate(cls, hook_results: HookResults) -> dict[str, Figure]:
        return {"linear": Figure()}


class SilentForwardHook(OutputMean):
    @classmethod
    def _hook(
        cls, module: nn.Module, inputs: tuple[Any, ...], output: Any
    ) -> dict[str, torch.Tensor] | None:
        return None

    @classmethod
    def _aggregate(cls, hook_results: HookResults) -> float:
        return float(len(hook_results))


class GradientNorm(BackwardHookScoreCallback[LinearModel]):
    @classmethod
    def _get_base_key(cls) -> str:
        return "GRADIENT_NORM"

    @classmethod
    def _get_layers(cls, model: LinearModel) -> Sequence[nn.Module]:
        return [model.linear]

    @classmethod
    def _hook(
        cls,
        module: nn.Module,
        grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> dict[str, torch.Tensor] | None:
        return {"t_out": t_grad.detach() for t_grad in grad_output if t_grad is not None}

    @classmethod
    def _aggregate(cls, hook_results: HookResults) -> float:
        return concatenate_outputs(hook_results=hook_results).norm().item()


class SilentBackwardHook(GradientNorm):
    @classmethod
    def _hook(
        cls,
        module: nn.Module,
        grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> dict[str, torch.Tensor] | None:
        return None

    @classmethod
    def _aggregate(cls, hook_results: HookResults) -> float:
        return float(len(hook_results))


class LayerMeans(ForwardHookScoreCollectionCallback[TwoLayerModel]):
    @classmethod
    def _get_base_key(cls) -> str:
        return "LAYER_MEANS"

    @classmethod
    def _get_layers(cls, model: TwoLayerModel) -> Sequence[nn.Module]:
        return [model.first, model.second]

    @classmethod
    def _hook(
        cls, module: nn.Module, inputs: tuple[Any, ...], output: Any
    ) -> dict[str, torch.Tensor] | None:
        return {"t_out": output.detach()}

    @classmethod
    def _aggregate(cls, hook_results: HookResults) -> dict[str, float]:
        return {
            layer_name: concatenate_batches(batches=batches).mean().item()
            for layer_name, batches in hook_results.items()
        }


class LayerGradientMeans(BackwardHookScoreCollectionCallback[TwoLayerModel]):
    @classmethod
    def _get_base_key(cls) -> str:
        return "LAYER_GRADIENT_MEANS"

    @classmethod
    def _get_layers(cls, model: TwoLayerModel) -> Sequence[nn.Module]:
        return [model.first, model.second]

    @classmethod
    def _hook(
        cls,
        module: nn.Module,
        grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> dict[str, torch.Tensor] | None:
        return {"t_out": t_grad.detach() for t_grad in grad_output if t_grad is not None}

    @classmethod
    def _aggregate(cls, hook_results: HookResults) -> dict[str, float]:
        return {
            layer_name: concatenate_batches(batches=batches).mean().item()
            for layer_name, batches in hook_results.items()
        }


class _PredictionOnBatch:
    @classmethod
    def _compute_on_batch(
        cls, model_input: PairInput, model_output: PairOutput
    ) -> dict[str, torch.Tensor]:
        return {"t_out": model_output["t_out"].detach() - model_input["t_targets"]}


class ResidualMean(_PredictionOnBatch, ModelIOScoreCallback[PairInput, PairOutput]):
    @classmethod
    def _get_base_key(cls) -> str:
        return "RESIDUAL_MEAN"

    @classmethod
    def _aggregate_batch_results(cls, ls_batch_results: list[dict[str, torch.Tensor]]) -> float:
        return concatenate_batches(batches=ls_batch_results).mean().item()


class ResidualArray(_PredictionOnBatch, ModelIOArrayCallback[PairInput, PairOutput]):
    @classmethod
    def _get_base_key(cls) -> str:
        return "RESIDUAL_ARRAY"

    @classmethod
    def _aggregate_batch_results(
        cls, ls_batch_results: list[dict[str, torch.Tensor]]
    ) -> np.ndarray:
        return concatenate_batches(batches=ls_batch_results).numpy()


class ResidualPlot(_PredictionOnBatch, ModelIOPlotCallback[PairInput, PairOutput]):
    @classmethod
    def _get_base_key(cls) -> str:
        return "RESIDUAL_PLOT"

    @classmethod
    def _aggregate_batch_results(cls, ls_batch_results: list[dict[str, torch.Tensor]]) -> Figure:
        return Figure()


class ResidualRange(_PredictionOnBatch, ModelIOScoreCollectionCallback[PairInput, PairOutput]):
    @classmethod
    def _get_base_key(cls) -> str:
        return "RESIDUAL_RANGE"

    @classmethod
    def _aggregate_batch_results(
        cls, ls_batch_results: list[dict[str, torch.Tensor]]
    ) -> dict[str, float]:
        t_residuals = concatenate_batches(batches=ls_batch_results)
        return {"min": t_residuals.min().item(), "max": t_residuals.max().item()}


class ResidualArrays(_PredictionOnBatch, ModelIOArrayCollectionCallback[PairInput, PairOutput]):
    @classmethod
    def _get_base_key(cls) -> str:
        return "RESIDUAL_ARRAYS"

    @classmethod
    def _aggregate_batch_results(
        cls, ls_batch_results: list[dict[str, torch.Tensor]]
    ) -> dict[str, np.ndarray]:
        return {"all": concatenate_batches(batches=ls_batch_results).numpy()}


class ResidualPlots(_PredictionOnBatch, ModelIOPlotCollectionCallback[PairInput, PairOutput]):
    @classmethod
    def _get_base_key(cls) -> str:
        return "RESIDUAL_PLOTS"

    @classmethod
    def _aggregate_batch_results(
        cls, ls_batch_results: list[dict[str, torch.Tensor]]
    ) -> dict[str, Figure]:
        return {"all": Figure()}
