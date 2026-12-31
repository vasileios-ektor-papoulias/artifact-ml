from enum import Enum
from types import ModuleType
from typing import Any, List, Tuple, Type, get_args, get_type_hints

import artifact_core.binary_classification.hyperparams as binary_classification_hyperparams
import artifact_core.table_comparison.hyperparams as table_comparison_hyperparams
import pytest
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core.binary_classification import (
    BinaryClassificationArrayCollectionType,
    BinaryClassificationArrayType,
    BinaryClassificationPlotCollectionType,
    BinaryClassificationPlotType,
    BinaryClassificationScoreCollectionType,
    BinaryClassificationScoreType,
)
from artifact_core.binary_classification.spi import (
    BinaryClassificationArrayCollectionRegistry,
    BinaryClassificationArrayRegistry,
    BinaryClassificationPlotCollectionRegistry,
    BinaryClassificationPlotRegistry,
    BinaryClassificationScoreCollectionRegistry,
    BinaryClassificationScoreRegistry,
)
from artifact_core.spi.orchestration import ArtifactRegistry
from artifact_core.table_comparison import (
    TableComparisonArrayCollectionType,
    TableComparisonArrayType,
    TableComparisonPlotCollectionType,
    TableComparisonPlotType,
    TableComparisonScoreCollectionType,
    TableComparisonScoreType,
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

TypeAndRegistry = Tuple[Type[ArtifactType], Type[ArtifactRegistry[Any, Any, Any, Any]]]

TOOLKITS: List[Tuple[ModuleType, List[TypeAndRegistry]]] = [
    (
        table_comparison_hyperparams,
        [
            (TableComparisonScoreType, TableComparisonScoreRegistry),
            (TableComparisonArrayType, TableComparisonArrayRegistry),
            (TableComparisonPlotType, TableComparisonPlotRegistry),
            (TableComparisonScoreCollectionType, TableComparisonScoreCollectionRegistry),
            (TableComparisonArrayCollectionType, TableComparisonArrayCollectionRegistry),
            (TableComparisonPlotCollectionType, TableComparisonPlotCollectionRegistry),
        ],
    ),
    (
        binary_classification_hyperparams,
        [
            (BinaryClassificationScoreType, BinaryClassificationScoreRegistry),
            (BinaryClassificationArrayType, BinaryClassificationArrayRegistry),
            (BinaryClassificationPlotType, BinaryClassificationPlotRegistry),
            (BinaryClassificationScoreCollectionType, BinaryClassificationScoreCollectionRegistry),
            (BinaryClassificationArrayCollectionType, BinaryClassificationArrayCollectionRegistry),
            (BinaryClassificationPlotCollectionType, BinaryClassificationPlotCollectionRegistry),
        ],
    ),
]

ARTIFACT_TYPES = [
    pytest.param(artifact_type, module, registry, id=str(artifact_type))
    for module, pairs in TOOLKITS
    for artifact_type_class, registry in pairs
    for artifact_type in artifact_type_class
]


def _find_enums(annotation: Any) -> List[Type[Enum]]:
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return [annotation]
    return [enum for argument in get_args(annotation) for enum in _find_enums(annotation=argument)]


@pytest.mark.unit
@pytest.mark.parametrize("artifact_type, module, registry", ARTIFACT_TYPES)
def test_hyperparams_class_is_exported(
    artifact_type: ArtifactType,
    module: ModuleType,
    registry: Type[ArtifactRegistry[Any, Any, Any, Any]],
):
    assert artifact_type.has_artifact_key
    hyperparams_class = artifact_type.artifact_key.hyperparams_class
    if hyperparams_class is NoArtifactHyperparams:
        return
    assert hyperparams_class.__name__ in module.__all__
    assert getattr(module, hyperparams_class.__name__) is hyperparams_class
    for annotation in get_type_hints(hyperparams_class).values():
        for enum in _find_enums(annotation=annotation):
            assert enum.__name__ in module.__all__
            assert getattr(module, enum.__name__) is enum


@pytest.mark.unit
@pytest.mark.parametrize("artifact_type, module, registry", ARTIFACT_TYPES)
def test_configured_hyperparams_are_of_the_class_in_the_key(
    mocker: MockerFixture,
    artifact_type: ArtifactType,
    module: ModuleType,
    registry: Type[ArtifactRegistry[Any, Any, Any, Any]],
):
    resource_spec = mocker.Mock()
    configured = registry.get(artifact_type=artifact_type, resource_spec=resource_spec)
    assert type(configured.hyperparams) is artifact_type.artifact_key.hyperparams_class
    for requested_type in (artifact_type, artifact_type.name):
        artifact = registry.get(
            artifact_type=requested_type,
            resource_spec=resource_spec,
            hyperparams=configured.hyperparams,
        )
        assert type(artifact) is type(configured)
        assert artifact.hyperparams is configured.hyperparams
