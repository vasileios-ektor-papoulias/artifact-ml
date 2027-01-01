import pytest
from artifact_core.binary_classification.spi import (
    BinaryClassificationArrayCollectionRegistry,
    BinaryClassificationArrayRegistry,
    BinaryClassificationPlotCollectionRegistry,
    BinaryClassificationPlotRegistry,
    BinaryClassificationScoreCollectionRegistry,
    BinaryClassificationScoreRegistry,
)
from artifact_core.spi.orchestration import ArtifactRegistry
from artifact_experiment.binary_classification._callback_factory import (
    BinaryClassificationCallbackFactory,
)
from pytest_mock import MockerFixture


@pytest.mark.parametrize(
    "modality, registry",
    [
        ("score", BinaryClassificationScoreRegistry),
        ("array", BinaryClassificationArrayRegistry),
        ("plot", BinaryClassificationPlotRegistry),
        ("score_collection", BinaryClassificationScoreCollectionRegistry),
        ("array_collection", BinaryClassificationArrayCollectionRegistry),
        ("plot_collection", BinaryClassificationPlotCollectionRegistry),
    ],
)
def test_build_callback_valid(
    mocker: MockerFixture, modality: str, registry: type[ArtifactRegistry]
) -> None:
    get = mocker.patch.object(target=registry, attribute="get")
    resource_spec = mocker.sentinel.resource_spec
    build_callback = getattr(BinaryClassificationCallbackFactory, f"build_{modality}_callback")
    callback = build_callback(**{f"{modality}_type": "CUSTOM"}, resource_spec=resource_spec)
    assert callback.base_key == "CUSTOM"
    get.assert_called_once_with(
        artifact_type="CUSTOM", resource_spec=resource_spec, hyperparams=None
    )
