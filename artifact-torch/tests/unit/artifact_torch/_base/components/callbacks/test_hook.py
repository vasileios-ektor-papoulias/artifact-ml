import pytest
from artifact_torch._base.components.resources.hook import HookCallbackResources

from tests._support.callbacks import OutputMean
from tests._support.data import build_batch
from tests._support.models import LinearModel


@pytest.mark.parametrize(
    "period, step, expected", [(1, 1, True), (2, 1, False), (2, 2, True), (0, 1, False)]
)
def test_attach_valid(period: int, step: int, expected: bool) -> None:
    callback = OutputMean(period=period)
    resources = HookCallbackResources(model=LinearModel(), step=step)
    assert callback.attach(resources=resources) is expected


def test_execute_valid_leaves_model_without_hooks() -> None:
    model = LinearModel(weight=1.0)
    callback = OutputMean(period=1)
    resources = HookCallbackResources(model=model, step=1)
    callback.attach(resources=resources)
    model(build_batch(features=[1.0], targets=[0.0]))
    callback.execute(resources=resources)
    assert callback.value == pytest.approx(1.0)
    model(build_batch(features=[100.0], targets=[0.0]))
    callback.attach(resources=resources)
    model(build_batch(features=[3.0], targets=[0.0]))
    callback.execute(resources=resources)
    assert callback.value == pytest.approx(3.0)
