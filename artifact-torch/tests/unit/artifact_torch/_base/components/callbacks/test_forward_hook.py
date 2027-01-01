import pytest
from artifact_torch._base.components.resources.hook import HookCallbackResources

from tests._support.callbacks import LayerMeans, OutputMean, SilentForwardHook
from tests._support.data import build_batch
from tests._support.models import LinearModel, TwoLayerModel


def test_execute_valid() -> None:
    model = LinearModel(weight=2.0)
    callback = OutputMean(period=1)
    resources = HookCallbackResources(model=model, step=1)
    callback.attach(resources=resources)
    model(build_batch(features=[1.0, 2.0], targets=[0.0, 0.0]))
    model(build_batch(features=[3.0, 4.0], targets=[0.0, 0.0]))
    callback.execute(resources=resources)
    assert callback.cache == {"OUTPUT_MEAN": pytest.approx(5.0)}


def test_execute_valid_when_hook_returns_nothing() -> None:
    model = LinearModel()
    callback = SilentForwardHook(period=1)
    resources = HookCallbackResources(model=model, step=1)
    callback.attach(resources=resources)
    model(build_batch(features=[1.0], targets=[0.0]))
    callback.execute(resources=resources)
    assert callback.value == 0.0


def test_execute_valid_keeps_layers_of_one_class_apart() -> None:
    model = TwoLayerModel(first_weight=2.0, second_weight=5.0)
    callback = LayerMeans(period=1)
    resources = HookCallbackResources(model=model, step=1)
    callback.attach(resources=resources)
    model(build_batch(features=[1.0, 3.0], targets=[0.0, 0.0]))
    callback.execute(resources=resources)
    assert callback.value == {"first": pytest.approx(4.0), "second": pytest.approx(20.0)}
