from pathlib import Path

import pytest

from tests._support.projects import run_project

CONFIGURATION = """
{
  "custom_artifacts_dir": "custom_artifacts",
  "scores": {"CUSTOM_SCORE": {"threshold": 0.5}}
}
"""

TABLE_COMPARISON_ARTIFACT = """
from dataclasses import dataclass

import pandas as pd
from artifact_core.spi.artifact import ArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactCatalog
from artifact_core.table_comparison import TableComparisonScoreType
from artifact_core.table_comparison.spi import TableComparisonScore, TableComparisonScoreRegistry


@dataclass(frozen=True)
class CustomScoreHyperparams(ArtifactHyperparams):
    threshold: float


class CustomScores(ArtifactCatalog):
    CUSTOM_SCORE = TableComparisonScoreType(hyperparams_class=CustomScoreHyperparams)


@TableComparisonScoreRegistry.register_artifact(artifact_type=CustomScores.CUSTOM_SCORE)
class CustomScore(TableComparisonScore[CustomScoreHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> float:
        return self._hyperparams.threshold
"""

TABLE_COMPARISON_SCRIPT = """
import pandas as pd
from artifact_core.table_comparison import TableComparisonEngine, TabularDataSpec

df = pd.DataFrame({"feature": [1.0, 2.0]})
resource_spec = TabularDataSpec.from_df(df=df, cts_features=["feature"], cat_features=[])
engine = TableComparisonEngine.build(resource_spec=resource_spec)
for hyperparams in [None, CustomScoreHyperparams(threshold=0.9), None]:
    score = engine.produce_dataset_comparison_score(
        score_type=CustomScores.CUSTOM_SCORE,
        dataset_real=df,
        dataset_synthetic=df,
        hyperparams=hyperparams,
    )
    print(score)
"""

BINARY_CLASSIFICATION_ARTIFACT = """
from dataclasses import dataclass

from artifact_core.binary_classification import BinaryClassificationScoreType
from artifact_core.binary_classification.spi import (
    BinaryClassificationScore,
    BinaryClassificationScoreRegistry,
)
from artifact_core.spi.artifact import ArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactCatalog


@dataclass(frozen=True)
class CustomScoreHyperparams(ArtifactHyperparams):
    threshold: float


class CustomScores(ArtifactCatalog):
    CUSTOM_SCORE = BinaryClassificationScoreType(hyperparams_class=CustomScoreHyperparams)


@BinaryClassificationScoreRegistry.register_artifact(artifact_type=CustomScores.CUSTOM_SCORE)
class CustomScore(BinaryClassificationScore[CustomScoreHyperparams]):
    def _evaluate_classification(self, true_class_store, classification_results) -> float:
        return self._hyperparams.threshold
"""

BINARY_CLASSIFICATION_SCRIPT = """
from artifact_core.binary_classification import BinaryClassificationEngine, BinaryClassSpec

resource_spec = BinaryClassSpec(class_names=["neg", "pos"], positive_class="pos")
engine = BinaryClassificationEngine.build(resource_spec=resource_spec)
for hyperparams in [None, CustomScoreHyperparams(threshold=0.9), None]:
    score = engine.produce_binary_classification_score(
        score_type=CustomScores.CUSTOM_SCORE,
        true={0: "neg", 1: "pos"},
        predicted={0: "neg", 1: "pos"},
        hyperparams=hyperparams,
    )
    print(score)
"""

MULTICLASS_CLASSIFICATION_ARTIFACT = """
from dataclasses import dataclass

from artifact_core.multiclass_classification import MulticlassClassificationScoreType
from artifact_core.multiclass_classification.spi import (
    MulticlassClassificationScore,
    MulticlassClassificationScoreRegistry,
)
from artifact_core.spi.artifact import ArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactCatalog


@dataclass(frozen=True)
class CustomScoreHyperparams(ArtifactHyperparams):
    threshold: float


class CustomScores(ArtifactCatalog):
    CUSTOM_SCORE = MulticlassClassificationScoreType(hyperparams_class=CustomScoreHyperparams)


@MulticlassClassificationScoreRegistry.register_artifact(artifact_type=CustomScores.CUSTOM_SCORE)
class CustomScore(MulticlassClassificationScore[CustomScoreHyperparams]):
    def _evaluate_classification(self, true_class_store, classification_results) -> float:
        return self._hyperparams.threshold
"""

MULTICLASS_CLASSIFICATION_SCRIPT = """
from artifact_core.multiclass_classification import ClassSpec, MulticlassClassificationEngine

resource_spec = ClassSpec(class_names=["a", "b", "c"])
engine = MulticlassClassificationEngine.build(resource_spec=resource_spec)
for hyperparams in [None, CustomScoreHyperparams(threshold=0.9), None]:
    score = engine.produce_multiclass_classification_score(
        score_type=CustomScores.CUSTOM_SCORE,
        true={0: "a", 1: "c"},
        predicted={0: "a", 1: "c"},
        hyperparams=hyperparams,
    )
    print(score)
"""

REGRESSION_ARTIFACT = """
from dataclasses import dataclass

from artifact_core.regression import RegressionScoreType
from artifact_core.regression.spi import RegressionScore, RegressionScoreRegistry
from artifact_core.spi.artifact import ArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactCatalog


@dataclass(frozen=True)
class CustomScoreHyperparams(ArtifactHyperparams):
    threshold: float


class CustomScores(ArtifactCatalog):
    CUSTOM_SCORE = RegressionScoreType(hyperparams_class=CustomScoreHyperparams)


@RegressionScoreRegistry.register_artifact(artifact_type=CustomScores.CUSTOM_SCORE)
class CustomScore(RegressionScore[CustomScoreHyperparams]):
    def _evaluate_regression(self, true_store, predicted_store) -> float:
        return self._hyperparams.threshold
"""

REGRESSION_SCRIPT = """
from artifact_core.regression import RegressionEngine, TargetSpec

engine = RegressionEngine.build(resource_spec=TargetSpec(target_name="x"))
for hyperparams in [None, CustomScoreHyperparams(threshold=0.9), None]:
    score = engine.produce_regression_score(
        score_type=CustomScores.CUSTOM_SCORE,
        true={0: 1.0, 1: 2.0},
        predicted={0: 1.0, 1: 2.0},
        hyperparams=hyperparams,
    )
    print(score)
"""


parametrize_toolkits = pytest.mark.parametrize(
    "toolkit, artifact, script",
    [
        ("table_comparison", TABLE_COMPARISON_ARTIFACT, TABLE_COMPARISON_SCRIPT),
        ("binary_classification", BINARY_CLASSIFICATION_ARTIFACT, BINARY_CLASSIFICATION_SCRIPT),
        (
            "multiclass_classification",
            MULTICLASS_CLASSIFICATION_ARTIFACT,
            MULTICLASS_CLASSIFICATION_SCRIPT,
        ),
        ("regression", REGRESSION_ARTIFACT, REGRESSION_SCRIPT),
    ],
    ids=["table_comparison", "binary_classification", "multiclass_classification", "regression"],
)


@parametrize_toolkits
@pytest.mark.parametrize("is_imported_before_the_toolkit", [True, False])
def test_custom_artifact(
    tmp_path: Path, toolkit: str, artifact: str, script: str, is_imported_before_the_toolkit: bool
) -> None:
    imports = [
        f"import artifact_core.{toolkit}",
        "from my_project.custom_artifacts.custom_score import CustomScoreHyperparams, CustomScores",
    ]
    process = run_project(
        project_dir=tmp_path / "my_project",
        toolkit=toolkit,
        configuration=CONFIGURATION,
        custom_artifact=artifact,
        script=script,
        imports=imports[::-1] if is_imported_before_the_toolkit else imports,
    )
    assert process.returncode == 0, process.stderr
    assert process.stdout.split() == ["0.5", "0.9", "0.5"]
    assert "Two artifact types are named" not in process.stderr


@parametrize_toolkits
def test_custom_artifact_imported_under_another_module_name(
    tmp_path: Path, toolkit: str, artifact: str, script: str
) -> None:
    process = run_project(
        project_dir=tmp_path / "my_project",
        toolkit=toolkit,
        configuration=CONFIGURATION,
        custom_artifact=artifact,
        script=script,
        imports=["from custom_artifacts.custom_score import CustomScoreHyperparams, CustomScores"],
    )
    assert process.returncode == 0, process.stderr
    assert process.stdout.split() == ["0.5", "0.9", "0.5"]
    expected_warning = (
        "Two artifact types are named CUSTOM_SCORE: "
        "my_project.custom_artifacts.custom_score.CustomScores.CUSTOM_SCORE and "
        "custom_artifacts.custom_score.CustomScores.CUSTOM_SCORE"
    )
    assert expected_warning in process.stderr
