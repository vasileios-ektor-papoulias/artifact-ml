from artifact_core._domains.classification.resources import ClassificationArtifactResources
from artifact_core._libs.resources.classification.class_store import ClassStore
from artifact_core._libs.resources.classification.classification_results import (
    ClassificationResults,
)

from tests._support.classification.resource_spec import DummyClassSpec

DummyClassStore = ClassStore[DummyClassSpec]
DummyClassificationResults = ClassificationResults[DummyClassSpec]
DummyClassificationArtifactResources = ClassificationArtifactResources[
    DummyClassStore, DummyClassificationResults
]
