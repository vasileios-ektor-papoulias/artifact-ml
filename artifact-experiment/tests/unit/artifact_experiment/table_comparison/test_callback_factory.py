import pytest
from artifact_core.spi.orchestration import ArtifactRegistry
from artifact_core.table_comparison.spi import (
    TableComparisonArrayCollectionRegistry,
    TableComparisonArrayRegistry,
    TableComparisonPlotCollectionRegistry,
    TableComparisonPlotRegistry,
    TableComparisonScoreCollectionRegistry,
    TableComparisonScoreRegistry,
)
from artifact_experiment.table_comparison._callback_factory import TableComparisonCallbackFactory
from pytest_mock import MockerFixture


@pytest.mark.parametrize(
    "modality, registry",
    [
        ("score", TableComparisonScoreRegistry),
        ("array", TableComparisonArrayRegistry),
        ("plot", TableComparisonPlotRegistry),
        ("score_collection", TableComparisonScoreCollectionRegistry),
        ("array_collection", TableComparisonArrayCollectionRegistry),
        ("plot_collection", TableComparisonPlotCollectionRegistry),
    ],
)
def test_build_callback_valid(
    mocker: MockerFixture, modality: str, registry: type[ArtifactRegistry]
) -> None:
    get = mocker.patch.object(target=registry, attribute="get")
    resource_spec = mocker.sentinel.resource_spec
    build_callback = getattr(TableComparisonCallbackFactory, f"build_{modality}_callback")
    callback = build_callback(**{f"{modality}_type": "CUSTOM"}, resource_spec=resource_spec)
    assert callback.base_key == "CUSTOM"
    get.assert_called_once_with(
        artifact_type="CUSTOM", resource_spec=resource_spec, hyperparams=None
    )
