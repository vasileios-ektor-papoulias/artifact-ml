import math

import pytest
from artifact_torch._base.components.resources.hook import HookCallbackResources
from artifact_torch._impl.callbacks.model_io.loss import LossCallback

from tests._support.data import build_batch
from tests._support.models import LinearModel, PairInput, PairOutput


class LosslessModel(LinearModel):
    def forward(self, model_input: PairInput, *args, **kwargs) -> PairOutput:
        return PairOutput(t_loss=None, t_out=model_input["t_features"])


def test_execute_valid() -> None:
    model = LinearModel(weight=1.0)
    callback = LossCallback(period=1)
    resources = HookCallbackResources(model=model, step=1)
    callback.attach(resources=resources)
    model(build_batch(features=[1.0], targets=[2.0]))
    model(build_batch(features=[1.0], targets=[4.0]))
    callback.execute(resources=resources)
    assert callback.cache == {"LOSS": pytest.approx(5.0)}


def test_execute_valid_without_batches() -> None:
    callback = LossCallback(period=1)
    callback.execute(resources=HookCallbackResources(model=LinearModel(), step=1))
    assert callback.value is not None
    assert math.isnan(callback.value)


def test_execute_raises_without_loss() -> None:
    model = LosslessModel()
    callback = LossCallback(period=1)
    callback.attach(resources=HookCallbackResources(model=model, step=1))
    batch = build_batch(features=[1.0], targets=[2.0])
    with pytest.raises(AssertionError, match="Loss tensor not provided"):
        model(batch)
