import numpy as np
import pytest
from artifact_torch._base.components.handler_suites.hook import HookCallbackHandlerSuite
from artifact_torch._base.components.resources.hook import HookCallbackResources
from matplotlib.figure import Figure

from tests._support.callbacks import (
    OutputArray,
    OutputArrays,
    OutputMean,
    OutputPlot,
    OutputPlots,
    OutputRange,
)
from tests._support.data import build_batch
from tests._support.models import LinearModel


@pytest.fixture
def suite() -> HookCallbackHandlerSuite[LinearModel]:
    return HookCallbackHandlerSuite[LinearModel].build(
        score_callbacks=[OutputMean(period=1)],
        array_callbacks=[OutputArray(period=1)],
        plot_callbacks=[OutputPlot(period=1)],
        score_collection_callbacks=[OutputRange(period=1)],
        array_collection_callbacks=[OutputArrays(period=1)],
        plot_collection_callbacks=[OutputPlots(period=1)],
    )


def test_execute_valid(suite: HookCallbackHandlerSuite[LinearModel]) -> None:
    model = LinearModel(weight=2.0)
    resources = HookCallbackResources(model=model, step=1)
    assert suite.attach(resources=resources)
    model(build_batch(features=[1.0, 3.0], targets=[0.0, 0.0]))
    suite.execute(resources=resources)
    assert suite.scores == {"OUTPUT_MEAN": pytest.approx(4.0)}
    np.testing.assert_allclose(suite.arrays["OUTPUT_ARRAY"], [2.0, 6.0])
    assert isinstance(suite.plots["OUTPUT_PLOT"], Figure)
    assert suite.score_collections == {"OUTPUT_RANGE": {"min": 2.0, "max": 6.0}}
    assert list(suite.array_collections) == ["OUTPUT_ARRAYS"]
    assert list(suite.plot_collections) == ["OUTPUT_PLOTS"]


def test_attach_valid_without_callbacks() -> None:
    suite = HookCallbackHandlerSuite[LinearModel].build(
        score_callbacks=[],
        array_callbacks=[],
        plot_callbacks=[],
        score_collection_callbacks=[],
        array_collection_callbacks=[],
        plot_collection_callbacks=[],
    )
    assert not suite.attach(resources=HookCallbackResources(model=LinearModel(), step=1))
