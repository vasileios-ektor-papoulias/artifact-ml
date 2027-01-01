import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path

PROJECT_DIR = Path(__file__).parents[3]
ERROR_PATTERN = r"(\w+\.py):(\d+):(?:\d+ -)? error:"

RefusedLines = Mapping[str, set[int]]


class TypeChecker(StrEnum):
    PYRIGHT = "pyright"
    MYPY = "mypy"


def check_types(directory: Path) -> Mapping[TypeChecker, RefusedLines]:
    _write_pyright_configuration(directory=directory)
    processes = {
        checker: subprocess.Popen(
            args=command,
            cwd=PROJECT_DIR,
            env={**os.environ, "MYPYPATH": str(PROJECT_DIR)},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
        )
        for checker, command in {
            TypeChecker.PYRIGHT: _get_pyright_command(directory=directory),
            TypeChecker.MYPY: _get_mypy_command(directory=directory),
        }.items()
    }
    return {
        checker: _read_refused_lines(process=process, directory=directory)
        for checker, process in processes.items()
    }


def _write_pyright_configuration(directory: Path) -> None:
    configuration = {"typeCheckingMode": "basic", "extraPaths": [str(PROJECT_DIR)]}
    configuration_filepath = directory / "pyrightconfig.json"
    configuration_filepath.write_text(data=json.dumps(obj=configuration), encoding="utf-8")


def _get_pyright_command(directory: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "pyright",
        f"--pythonpath={sys.executable}",
        "--level=error",
        f"--project={directory}",
    ]


def _get_mypy_command(directory: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "mypy",
        "--config-file=",
        f"--cache-dir={directory / 'cache'}",
        "--explicit-package-bases",
        "--follow-imports=silent",
        "--ignore-missing-imports",
        "--no-pretty",
        *map(str, directory.glob(pattern="*.py")),
    ]


def _read_refused_lines(process: subprocess.Popen[str], directory: Path) -> RefusedLines:
    output, _ = process.communicate()
    assert process.returncode in (0, 1), output
    refused_lines: dict[str, set[int]] = {
        path.name: set() for path in directory.glob(pattern="*.py")
    }
    for filename, line in re.findall(pattern=ERROR_PATTERN, string=output):
        refused_lines[filename].add(int(line))
    return refused_lines
