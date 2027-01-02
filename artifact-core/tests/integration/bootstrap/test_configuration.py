from pathlib import Path

import pytest

from tests._support.projects import run_project

SCRIPT = """
from artifact_core.regression import RegressionEngine, RegressionScores, TargetSpec

engine = RegressionEngine.build(resource_spec=TargetSpec())
engine.produce_regression_score(
    score_type=RegressionScores.MAE, true={0: 1.0}, predicted={0: 2.0}
)
"""


@pytest.mark.parametrize(
    "configuration, expected_message",
    [
        (
            '{"score": {}}',
            "Unknown sections in the configuration of regression: ['score']",
        ),
        (
            '{"scores": {"MEAN_ABSOLUTE_ERROR": {}}}',
            "not registered with RegressionScoreRegistry: ['MEAN_ABSOLUTE_ERROR']",
        ),
    ],
)
def test_unknown_names_raise(tmp_path: Path, configuration: str, expected_message: str) -> None:
    process = run_project(
        project_dir=tmp_path / "my_project",
        toolkit="regression",
        configuration=configuration,
        custom_artifact="",
        script=SCRIPT,
        imports=[],
    )
    assert process.returncode != 0
    assert expected_message in process.stderr
