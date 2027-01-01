import pytest
from artifact_torch._base.components.resources.hook import HookCallbackResources

from tests._support.callbacks import ResidualMean
from tests._support.data import build_batch
from tests._support.models import LinearModel


def test_execute_valid() -> None:
    model = LinearModel(weight=2.0)
    callback = ResidualMean(period=1)
    resources = HookCallbackResources(model=model, step=1)
    callback.attach(resources=resources)
    model(build_batch(features=[1.0, 2.0], targets=[1.0, 1.0]))
    model(build_batch(features=[3.0], targets=[1.0]))
    callback.execute(resources=resources)
    assert callback.cache == {"RESIDUAL_MEAN": pytest.approx(3.0)}
