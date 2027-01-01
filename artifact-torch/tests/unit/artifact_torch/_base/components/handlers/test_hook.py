import pytest
from artifact_torch._base.components.handlers.hook import HookCallbackHandler
from artifact_torch._base.components.resources.hook import HookCallbackResources

from tests._support.callbacks import OutputMean
from tests._support.data import build_batch
from tests._support.models import LinearModel


@pytest.mark.parametrize(
    "periods, expected", [([], False), ([2], False), ([1], True), ([1, 2], True), ([2, 1], True)]
)
def test_attach_valid(periods: list[int], expected: bool) -> None:
    handler = HookCallbackHandler[LinearModel, float](
        callbacks=[OutputMean(period=period) for period in periods]
    )
    resources = HookCallbackResources(model=LinearModel(), step=1)
    assert handler.attach(resources=resources) is expected


def test_execute_valid() -> None:
    model = LinearModel(weight=2.0)
    handler = HookCallbackHandler[LinearModel, float](callbacks=[OutputMean(period=1)])
    resources = HookCallbackResources(model=model, step=1)
    handler.attach(resources=resources)
    model(build_batch(features=[1.0], targets=[0.0]))
    handler.execute(resources=resources)
    assert handler.active_cache == {"OUTPUT_MEAN": pytest.approx(2.0)}
