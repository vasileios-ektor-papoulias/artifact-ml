from typing import Any

import pytest
from artifact_core.regression.spi import (
    RegressionArrayCollectionRegistry,
    RegressionArrayRegistry,
    RegressionPlotCollectionRegistry,
    RegressionPlotRegistry,
    RegressionScoreCollectionRegistry,
    RegressionScoreRegistry,
)
from artifact_core.spi.orchestration import ArtifactRegistry, ArtifactType
from artifact_experiment.regression._callback_factory import RegressionCallbackFactory
from pytest_mock import MockerFixture


@pytest.mark.parametrize(
    "modality, registry",
    [
        ("score", RegressionScoreRegistry),
        ("array", RegressionArrayRegistry),
        ("plot", RegressionPlotRegistry),
        ("score_collection", RegressionScoreCollectionRegistry),
        ("array_collection", RegressionArrayCollectionRegistry),
        ("plot_collection", RegressionPlotCollectionRegistry),
    ],
)
def test_build_callback_valid(
    mocker: MockerFixture, modality: str, registry: type[ArtifactRegistry[Any, Any, Any]]
) -> None:
    get = mocker.patch.object(target=registry, attribute="get")
    resource_spec = mocker.sentinel.resource_spec
    artifact_type = mocker.Mock(name="artifact_type", spec_set=ArtifactType[Any, Any, Any])
    build_callback = getattr(RegressionCallbackFactory, f"build_{modality}_callback")
    callback = build_callback(**{f"{modality}_type": artifact_type}, resource_spec=resource_spec)
    assert callback.base_key is artifact_type.name
    get.assert_called_once_with(
        artifact_type=artifact_type, resource_spec=resource_spec, hyperparams=None
    )
