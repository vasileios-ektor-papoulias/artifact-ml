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
from artifact_core.table_comparison.spi import TableComparisonScore, TableComparisonScoreRegistry


@TableComparisonScoreRegistry.register_custom_artifact_hyperparams(artifact_type="CUSTOM_SCORE")
@dataclass(frozen=True)
class CustomScoreHyperparams(ArtifactHyperparams):
    threshold: float


@TableComparisonScoreRegistry.register_custom_artifact(artifact_type="CUSTOM_SCORE")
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
for hyperparams in [None, {"threshold": 0.9}, None]:
    score = engine.produce_dataset_comparison_score(
        score_type="CUSTOM_SCORE",
        dataset_real=df,
        dataset_synthetic=df,
        hyperparams=hyperparams,
    )
    print(score)
"""

BINARY_CLASSIFICATION_ARTIFACT = """
from dataclasses import dataclass

from artifact_core.binary_classification.spi import (
    BinaryClassificationScore,
    BinaryClassificationScoreRegistry,
)
from artifact_core.spi.artifact import ArtifactHyperparams


@BinaryClassificationScoreRegistry.register_custom_artifact_hyperparams(
    artifact_type="CUSTOM_SCORE"
)
@dataclass(frozen=True)
class CustomScoreHyperparams(ArtifactHyperparams):
    threshold: float


@BinaryClassificationScoreRegistry.register_custom_artifact(artifact_type="CUSTOM_SCORE")
class CustomScore(BinaryClassificationScore[CustomScoreHyperparams]):
    def _evaluate_classification(self, true_class_store, classification_results) -> float:
        return self._hyperparams.threshold
"""

BINARY_CLASSIFICATION_SCRIPT = """
from artifact_core.binary_classification import BinaryClassificationEngine, BinaryClassSpec

resource_spec = BinaryClassSpec(class_names=["neg", "pos"], positive_class="pos")
engine = BinaryClassificationEngine.build(resource_spec=resource_spec)
for hyperparams in [None, {"threshold": 0.9}, None]:
    score = engine.produce_binary_classification_score(
        score_type="CUSTOM_SCORE",
        true={0: "neg", 1: "pos"},
        predicted={0: "neg", 1: "pos"},
        hyperparams=hyperparams,
    )
    print(score)
"""


@pytest.mark.parametrize(
    "toolkit, artifact, script",
    [
        ("table_comparison", TABLE_COMPARISON_ARTIFACT, TABLE_COMPARISON_SCRIPT),
        ("binary_classification", BINARY_CLASSIFICATION_ARTIFACT, BINARY_CLASSIFICATION_SCRIPT),
    ],
    ids=["table_comparison", "binary_classification"],
)
def test_custom_artifact_with_hyperparams(
    tmp_path: Path, toolkit: str, artifact: str, script: str
) -> None:
    config_dir = tmp_path / ".artifact-ml"
    config_dir.mkdir()
    (config_dir / f"{toolkit}.json").write_text(CONFIGURATION, encoding="utf-8")
    custom_artifacts_dir = tmp_path / "custom_artifacts"
    custom_artifacts_dir.mkdir()
    (custom_artifacts_dir / "__init__.py").touch()
    (custom_artifacts_dir / "custom_score.py").write_text(artifact, encoding="utf-8")
    script_filepath = tmp_path / "script.py"
    script_filepath.write_text(script, encoding="utf-8")
    process = subprocess.run(
        [sys.executable, str(script_filepath)], cwd=tmp_path, capture_output=True, text=True
    )
    assert process.returncode == 0, process.stderr
    assert process.stdout.split() == ["0.5", "0.9", "0.5"]
