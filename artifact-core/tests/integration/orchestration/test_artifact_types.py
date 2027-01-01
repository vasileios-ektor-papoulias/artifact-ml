import re
from dataclasses import asdict
from enum import Enum
from types import ModuleType
from typing import Any, get_args, get_type_hints

import artifact_core.binary_classification.hyperparams as binary_classification_hyperparams
import artifact_core.multiclass_classification.hyperparams as multiclass_classification_hyperparams
import artifact_core.regression.hyperparams as regression_hyperparams
import artifact_core.table_comparison.hyperparams as table_comparison_hyperparams
import pytest
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core.binary_classification import (
    BinaryClassificationArrayCollections,
    BinaryClassificationArrays,
    BinaryClassificationPlotCollections,
    BinaryClassificationPlots,
    BinaryClassificationScoreCollections,
    BinaryClassificationScores,
)
from artifact_core.binary_classification.spi import (
    BinaryClassificationArrayCollectionRegistry,
    BinaryClassificationArrayRegistry,
    BinaryClassificationPlotCollectionRegistry,
    BinaryClassificationPlotRegistry,
    BinaryClassificationScoreCollectionRegistry,
    BinaryClassificationScoreRegistry,
)
from artifact_core.multiclass_classification import (
    MulticlassClassificationArrayCollections,
    MulticlassClassificationArrays,
    MulticlassClassificationPlotCollections,
    MulticlassClassificationPlots,
    MulticlassClassificationScoreCollections,
    MulticlassClassificationScores,
)
from artifact_core.multiclass_classification.spi import (
    MulticlassClassificationArrayCollectionRegistry,
    MulticlassClassificationArrayRegistry,
    MulticlassClassificationPlotCollectionRegistry,
    MulticlassClassificationPlotRegistry,
    MulticlassClassificationScoreCollectionRegistry,
    MulticlassClassificationScoreRegistry,
)
from artifact_core.regression import (
    RegressionArrayCollections,
    RegressionArrays,
    RegressionPlotCollections,
    RegressionPlots,
    RegressionScoreCollections,
    RegressionScores,
)
from artifact_core.regression.spi import (
    RegressionArrayCollectionRegistry,
    RegressionArrayRegistry,
    RegressionPlotCollectionRegistry,
    RegressionPlotRegistry,
    RegressionScoreCollectionRegistry,
    RegressionScoreRegistry,
)
from artifact_core.spi.orchestration import ArtifactRegistry
from artifact_core.table_comparison import (
    TableComparisonArrayCollections,
    TableComparisonArrays,
    TableComparisonPlotCollections,
    TableComparisonPlots,
    TableComparisonScoreCollections,
    TableComparisonScores,
)
from artifact_core.table_comparison.spi import (
    TableComparisonArrayCollectionRegistry,
    TableComparisonArrayRegistry,
    TableComparisonPlotCollectionRegistry,
    TableComparisonPlotRegistry,
    TableComparisonScoreCollectionRegistry,
    TableComparisonScoreRegistry,
)
from pytest_mock import MockerFixture

CatalogAndRegistry = tuple[type[ArtifactCatalog], type[ArtifactRegistry[Any, Any, Any]]]

TOOLKITS: list[tuple[ModuleType, list[CatalogAndRegistry]]] = [
    (
        table_comparison_hyperparams,
        [
            (TableComparisonScores, TableComparisonScoreRegistry),
            (TableComparisonArrays, TableComparisonArrayRegistry),
            (TableComparisonPlots, TableComparisonPlotRegistry),
            (TableComparisonScoreCollections, TableComparisonScoreCollectionRegistry),
            (TableComparisonArrayCollections, TableComparisonArrayCollectionRegistry),
            (TableComparisonPlotCollections, TableComparisonPlotCollectionRegistry),
        ],
    ),
    (
        binary_classification_hyperparams,
        [
            (BinaryClassificationScores, BinaryClassificationScoreRegistry),
            (BinaryClassificationArrays, BinaryClassificationArrayRegistry),
            (BinaryClassificationPlots, BinaryClassificationPlotRegistry),
            (BinaryClassificationScoreCollections, BinaryClassificationScoreCollectionRegistry),
            (BinaryClassificationArrayCollections, BinaryClassificationArrayCollectionRegistry),
            (BinaryClassificationPlotCollections, BinaryClassificationPlotCollectionRegistry),
        ],
    ),
    (
        multiclass_classification_hyperparams,
        [
            (MulticlassClassificationScores, MulticlassClassificationScoreRegistry),
            (MulticlassClassificationArrays, MulticlassClassificationArrayRegistry),
            (MulticlassClassificationPlots, MulticlassClassificationPlotRegistry),
            (
                MulticlassClassificationScoreCollections,
                MulticlassClassificationScoreCollectionRegistry,
            ),
            (
                MulticlassClassificationArrayCollections,
                MulticlassClassificationArrayCollectionRegistry,
            ),
            (
                MulticlassClassificationPlotCollections,
                MulticlassClassificationPlotCollectionRegistry,
            ),
        ],
    ),
    (
        regression_hyperparams,
        [
            (RegressionScores, RegressionScoreRegistry),
            (RegressionArrays, RegressionArrayRegistry),
            (RegressionPlots, RegressionPlotRegistry),
            (RegressionScoreCollections, RegressionScoreCollectionRegistry),
            (RegressionArrayCollections, RegressionArrayCollectionRegistry),
            (RegressionPlotCollections, RegressionPlotCollectionRegistry),
        ],
    ),
]

ARTIFACT_TYPES = [
    pytest.param(artifact_type, module, registry, id=repr(artifact_type))
    for module, pairs in TOOLKITS
    for catalog, registry in pairs
    for artifact_type in catalog.get_artifact_types()
]

PLOTS_AND_ARRAYS: list[tuple[CatalogAndRegistry, CatalogAndRegistry]] = [
    (
        (TableComparisonPlots, TableComparisonPlotRegistry),
        (TableComparisonArrays, TableComparisonArrayRegistry),
    ),
    (
        (TableComparisonPlotCollections, TableComparisonPlotCollectionRegistry),
        (TableComparisonArrayCollections, TableComparisonArrayCollectionRegistry),
    ),
    (
        (BinaryClassificationPlots, BinaryClassificationPlotRegistry),
        (BinaryClassificationArrays, BinaryClassificationArrayRegistry),
    ),
    (
        (BinaryClassificationPlotCollections, BinaryClassificationPlotCollectionRegistry),
        (BinaryClassificationArrayCollections, BinaryClassificationArrayCollectionRegistry),
    ),
    (
        (MulticlassClassificationPlots, MulticlassClassificationPlotRegistry),
        (MulticlassClassificationArrays, MulticlassClassificationArrayRegistry),
    ),
    (
        (MulticlassClassificationPlotCollections, MulticlassClassificationPlotCollectionRegistry),
        (MulticlassClassificationArrayCollections, MulticlassClassificationArrayCollectionRegistry),
    ),
    (
        (RegressionPlots, RegressionPlotRegistry),
        (RegressionArrays, RegressionArrayRegistry),
    ),
]

PLOT_TYPES = [
    pytest.param(plot_type, plot_registry, array_catalog, array_registry, id=repr(plot_type))
    for (plot_catalog, plot_registry), (array_catalog, array_registry) in PLOTS_AND_ARRAYS
    for plot_type in plot_catalog.get_artifact_types()
]

IRREGULAR_ARRAY_NAMES = {"CONFUSION_MATRIX_PLOTS": "CONFUSION_MATRICES"}


def _find_enums(annotation: Any) -> list[type[Enum]]:
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return [annotation]
    return [enum for argument in get_args(annotation) for enum in _find_enums(annotation=argument)]


@pytest.mark.parametrize("artifact_type, module, registry", ARTIFACT_TYPES)
def test_hyperparams_class_is_exported(
    artifact_type: ArtifactType[Any, Any, Any],
    module: ModuleType,
    registry: type[ArtifactRegistry[Any, Any, Any]],
) -> None:
    hyperparams_class = artifact_type.hyperparams_class
    if hyperparams_class is NoArtifactHyperparams:
        return
    assert hyperparams_class.__name__ in module.__all__
    assert getattr(module, hyperparams_class.__name__) is hyperparams_class
    for annotation in get_type_hints(hyperparams_class).values():
        for enum in _find_enums(annotation=annotation):
            assert enum.__name__ in module.__all__
            assert getattr(module, enum.__name__) is enum


@pytest.mark.parametrize("plot_type, plot_registry, array_catalog, array_registry", PLOT_TYPES)
def test_plot_has_an_array(
    mocker: MockerFixture,
    plot_type: ArtifactType[Any, Any, Any],
    plot_registry: type[ArtifactRegistry[Any, Any, Any]],
    array_catalog: type[ArtifactCatalog],
    array_registry: type[ArtifactRegistry[Any, Any, Any]],
) -> None:
    array_name = IRREGULAR_ARRAY_NAMES.get(
        plot_type.name, re.sub(pattern="_PLOT(S?)$", repl=r"\1", string=plot_type.name)
    )
    array_type = getattr(array_catalog, array_name)
    plot = plot_registry.get(artifact_type=plot_type, resource_spec=mocker.Mock())
    array = array_registry.get(artifact_type=array_type, resource_spec=mocker.Mock())
    assert asdict(array.hyperparams) == asdict(plot.hyperparams)


@pytest.mark.parametrize("artifact_type, module, registry", ARTIFACT_TYPES)
def test_configured_hyperparams_are_of_the_class_of_the_artifact_type(
    mocker: MockerFixture,
    artifact_type: ArtifactType[Any, Any, Any],
    module: ModuleType,
    registry: type[ArtifactRegistry[Any, Any, Any]],
) -> None:
    resource_spec = mocker.Mock()
    configured = registry.get(artifact_type=artifact_type, resource_spec=resource_spec)
    assert type(configured.hyperparams) is artifact_type.hyperparams_class
    artifact = registry.get(
        artifact_type=artifact_type,
        resource_spec=resource_spec,
        hyperparams=configured.hyperparams,
    )
    assert type(artifact) is type(configured)
    assert artifact.hyperparams is configured.hyperparams
