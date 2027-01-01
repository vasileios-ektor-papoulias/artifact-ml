import os
import subprocess
import sys
from pathlib import Path

import pytest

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


TOOLKITS = pytest.mark.parametrize(
    "toolkit, artifact, script",
    [
        ("table_comparison", TABLE_COMPARISON_ARTIFACT, TABLE_COMPARISON_SCRIPT),
        ("binary_classification", BINARY_CLASSIFICATION_ARTIFACT, BINARY_CLASSIFICATION_SCRIPT),
    ],
    ids=["table_comparison", "binary_classification"],
)


def _run_project(
    project_dir: Path, toolkit: str, artifact: str, script: str, imports: list[str]
) -> subprocess.CompletedProcess[str]:
    config_dir = project_dir / ".artifact-ml"
    config_dir.mkdir(parents=True)
    (config_dir / f"{toolkit}.json").write_text(CONFIGURATION, encoding="utf-8")
    custom_artifacts_dir = project_dir / "custom_artifacts"
    custom_artifacts_dir.mkdir()
    (custom_artifacts_dir / "__init__.py").touch()
    (custom_artifacts_dir / "custom_score.py").write_text(artifact, encoding="utf-8")
    script_filepath = project_dir / "script.py"
    script_filepath.write_text("\n".join(imports) + script, encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(script_filepath)],
        cwd=project_dir,
        env={**os.environ, "PYTHONPATH": str(project_dir.parent)},
        capture_output=True,
        text=True,
    )


@TOOLKITS
@pytest.mark.parametrize("is_imported_before_the_toolkit", [True, False])
def test_custom_artifact(
    tmp_path: Path, toolkit: str, artifact: str, script: str, is_imported_before_the_toolkit: bool
) -> None:
    imports = [
        f"import artifact_core.{toolkit}",
        "from my_project.custom_artifacts.custom_score import CustomScoreHyperparams, CustomScores",
    ]
    process = _run_project(
        project_dir=tmp_path / "my_project",
        toolkit=toolkit,
        artifact=artifact,
        script=script,
        imports=imports[::-1] if is_imported_before_the_toolkit else imports,
    )
    assert process.returncode == 0, process.stderr
    assert process.stdout.split() == ["0.5", "0.9", "0.5"]
    assert "Two artifact types are named" not in process.stderr


@TOOLKITS
def test_custom_artifact_imported_under_another_module_name(
    tmp_path: Path, toolkit: str, artifact: str, script: str
) -> None:
    process = _run_project(
        project_dir=tmp_path / "my_project",
        toolkit=toolkit,
        artifact=artifact,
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
