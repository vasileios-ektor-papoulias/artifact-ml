import numpy as np
import pytest
from artifact_torch._base.components.handler_suites.model_io import ModelIOCallbackHandlerSuite
from artifact_torch._base.components.resources.hook import HookCallbackResources
from matplotlib.figure import Figure

from tests._support.callbacks import (
    ResidualArray,
    ResidualArrays,
    ResidualMean,
    ResidualPlot,
    ResidualPlots,
    ResidualRange,
)
from tests._support.data import build_batch
from tests._support.models import LinearModel, PairInput, PairOutput


@pytest.fixture
def suite() -> ModelIOCallbackHandlerSuite[PairInput, PairOutput]:
    return ModelIOCallbackHandlerSuite[PairInput, PairOutput].build(
        score_callbacks=[ResidualMean(period=1)],
        array_callbacks=[ResidualArray(period=1)],
        plot_callbacks=[ResidualPlot(period=1)],
        score_collection_callbacks=[ResidualRange(period=1)],
        array_collection_callbacks=[ResidualArrays(period=1)],
        plot_collection_callbacks=[ResidualPlots(period=1)],
    )


def test_execute_valid(suite: ModelIOCallbackHandlerSuite[PairInput, PairOutput]) -> None:
    model = LinearModel(weight=2.0)
    resources = HookCallbackResources(model=model, step=1)
    assert suite.attach(resources=resources)
    model(build_batch(features=[1.0, 3.0], targets=[0.0, 0.0]))
    suite.execute(resources=resources)
    assert suite.scores == {"RESIDUAL_MEAN": pytest.approx(4.0)}
    np.testing.assert_allclose(suite.arrays["RESIDUAL_ARRAY"], [2.0, 6.0])
    assert isinstance(suite.plots["RESIDUAL_PLOT"], Figure)
    assert suite.score_collections == {"RESIDUAL_RANGE": {"min": 2.0, "max": 6.0}}
    assert list(suite.array_collections) == ["RESIDUAL_ARRAYS"]
    assert list(suite.plot_collections) == ["RESIDUAL_PLOTS"]


def test_attach_valid_without_callbacks() -> None:
    suite = ModelIOCallbackHandlerSuite[PairInput, PairOutput].build(
        score_callbacks=[],
        array_callbacks=[],
        plot_callbacks=[],
        score_collection_callbacks=[],
        array_collection_callbacks=[],
        plot_collection_callbacks=[],
    )
    assert not suite.attach(resources=HookCallbackResources(model=LinearModel(), step=1))
