import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path


def run_project(
    project_dir: Path,
    toolkit: str,
    configuration: str,
    custom_artifact: str,
    imports: Sequence[str],
    script: str,
) -> subprocess.CompletedProcess[str]:
    script_filepath = project_dir / "script.py"
    for filepath, text in {
        project_dir / ".artifact-ml" / f"{toolkit}.json": configuration,
        project_dir / "custom_artifacts" / "__init__.py": "",
        project_dir / "custom_artifacts" / "custom_score.py": custom_artifact,
        script_filepath: "\n".join([*imports, script]),
    }.items():
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.write_text(data=text, encoding="utf-8")
    return subprocess.run(
        args=[sys.executable, str(script_filepath)],
        cwd=project_dir,
        env={**os.environ, "PYTHONPATH": str(project_dir.parent)},
        capture_output=True,
        text=True,
    )
