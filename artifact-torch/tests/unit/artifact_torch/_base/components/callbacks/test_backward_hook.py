import pytest
from artifact_torch._base.components.callbacks.backward_hook import BackwardHookCallback
from artifact_torch._base.components.resources.hook import HookCallbackResources

from tests._support.callbacks import GradientNorm, SilentBackwardHook
from tests._support.data import build_batch
from tests._support.models import LinearModel


@pytest.mark.parametrize(
    "callback, expected",
    # the loss is (w - 2)^2, so its gradient with respect to the output is 2(w - 2)
    [(GradientNorm(period=1), 4.0), (SilentBackwardHook(period=1), 0.0)],
)
def test_execute_valid(callback: BackwardHookCallback, expected: float) -> None:
    model = LinearModel(weight=4.0)
    resources = HookCallbackResources(model=model, step=1)
    callback.attach(resources=resources)
    model.backpropagate(model_input=build_batch(features=[1.0], targets=[2.0]))
    callback.execute(resources=resources)
    assert callback.value == pytest.approx(expected)


def test_execute_valid_over_several_batches() -> None:
    model = LinearModel(weight=4.0)
    callback = GradientNorm(period=1)
    resources = HookCallbackResources(model=model, step=1)
    callback.attach(resources=resources)
    model.backpropagate(model_input=build_batch(features=[1.0], targets=[2.5]))
    model.backpropagate(model_input=build_batch(features=[1.0], targets=[2.0]))
    callback.execute(resources=resources)
    assert callback.value == pytest.approx(5.0)
