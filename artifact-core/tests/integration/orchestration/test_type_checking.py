import ast
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import pytest

PROJECT_DIR = Path(__file__).parents[3]
USES_FILEPATH = PROJECT_DIR / "tests" / "_support" / "type_checking" / "uses.py"


class EngineMethods(NamedTuple):
    engine: str
    resources: str
    prefix: str
    inputs: dict[str, str]


ENGINE_METHODS = [
    EngineMethods(
        engine="ToolkitEngine",
        resources="ToolkitResources",
        prefix="",
        inputs={"resources": "ToolkitResources"},
    ),
    EngineMethods(
        engine="ToolkitDatasetComparisonEngine",
        resources="ToolkitDatasetComparisonResources",
        prefix="dataset_comparison_",
        inputs={"dataset_real": "ToolkitResources", "dataset_synthetic": "ToolkitResources"},
    ),
    EngineMethods(
        engine="ToolkitClassificationEngine",
        resources="ToolkitClassificationResources",
        prefix="classification_",
        inputs={
            "true_class_store": "BinaryClassStore",
            "classification_results": "BinaryClassificationResults",
        },
    ),
    EngineMethods(
        engine="BinaryClassificationEngine",
        resources="ToolkitClassificationResources",
        prefix="binary_classification_",
        inputs={
            "true": "Mapping[int, str]",
            "predicted": "Mapping[int, str]",
            "probs_pos": "Mapping[int, float]",
        },
    ),
]
RESULTS = {
    "score": "Score",
    "array": "Array",
    "plot": "Plot",
    "score_collection": "ScoreCollection",
    "array_collection": "ArrayCollection",
    "plot_collection": "PlotCollection",
}
MEAN = "MeanHyperparams(trim=0.1)"
SPREAD = "SpreadHyperparams(block=5)"
MAPPING = "{'trim': 0.1}"


class GeneratedUse(NamedTuple):
    name: str
    statement: str
    is_accepted: bool


def _generate_uses(methods: EngineMethods, modality: str) -> Iterator[GeneratedUse]:
    result = RESULTS[modality]
    other_result = "Array" if modality == "plot" else "Plot"
    method = f"produce_{methods.prefix}{modality}"
    artifact_types = {
        "mean": f"ArtifactType[{methods.resources}, {result}, MeanHyperparams]",
        "other_kind": f"ArtifactType[{methods.resources}, {other_result}, MeanHyperparams]",
        "other_toolkit": f"ArtifactType[OtherToolkitResources, {result}, MeanHyperparams]",
    }
    parameters = ", ".join(
        f"{name}: {annotation}" for name, annotation in (artifact_types | methods.inputs).items()
    )
    inputs = ", ".join(f"{name}={name}" for name in methods.inputs)
    for name, artifact_type, hyperparams, is_accepted in [
        ("artifact_type", "mean", None, True),
        ("artifact_type_with_hyperparams", "mean", MEAN, True),
        ("hyperparams_of_another_artifact", "mean", SPREAD, False),
        ("mapping_as_hyperparams", "mean", MAPPING, False),
        ("string_as_artifact_type", "'MEAN'", None, False),
        ("artifact_type_of_another_kind", "other_kind", None, False),
        ("artifact_type_of_another_kind_with_hyperparams", "other_kind", MEAN, False),
        ("artifact_type_of_another_toolkit", "other_toolkit", None, False),
    ]:
        arguments = f"{modality}_type={artifact_type}, {inputs}"
        if hyperparams is not None:
            arguments = f"{arguments}, hyperparams={hyperparams}"
        yield GeneratedUse(
            name=f"{method}-{name}",
            statement=(
                f"def _(engine: {methods.engine}, {parameters}) -> None: "
                f"assert_type(engine.{method}({arguments}), {result})"
            ),
            is_accepted=is_accepted,
        )


CHECKERS = ["pyright", "mypy"]
GENERATED_FILENAME = "generated_uses.py"
GENERATED_IMPORTS = [
    "from collections.abc import Mapping",
    "from typing import assert_type",
    "from artifact_core.binary_classification import BinaryClassificationEngine",
    "from artifact_core.typing import *",
    "from tests._support.type_checking.toolkit import *",
]
GENERATED_USES = [
    use
    for methods in ENGINE_METHODS
    for modality in RESULTS
    for use in _generate_uses(methods=methods, modality=modality)
]


def _get_functions() -> list[ast.FunctionDef]:
    module = ast.parse(USES_FILEPATH.read_text(encoding="utf-8"))
    return [node for node in module.body if isinstance(node, ast.FunctionDef)]


def _get_lines(statement: ast.stmt) -> set[int]:
    decorators = statement.decorator_list if isinstance(statement, ast.ClassDef) else []
    nodes: list[ast.stmt | ast.expr] = [statement, *decorators]
    first_line = min(node.lineno for node in nodes)
    assert statement.end_lineno is not None
    return set(range(first_line, statement.end_lineno + 1))


def _get_pyright_command(directory: Path) -> list[str]:
    configuration = {"typeCheckingMode": "basic", "extraPaths": [str(PROJECT_DIR)]}
    (directory / "pyrightconfig.json").write_text(json.dumps(configuration), encoding="utf-8")
    return [
        *(sys.executable, "-m", "pyright", "--pythonpath", sys.executable),
        *("--level", "error", "--project", str(directory)),
    ]


def _get_mypy_command(directory: Path) -> list[str]:
    return [
        *(sys.executable, "-m", "mypy", "--config-file=", f"--cache-dir={directory / 'cache'}"),
        *("--explicit-package-bases", "--follow-imports=silent", "--ignore-missing-imports"),
        *("--no-pretty", *map(str, directory.glob("*.py"))),
    ]


@pytest.fixture(scope="module")
def checker_to_refused_lines(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, dict[str, set[int]]]:
    directory = tmp_path_factory.mktemp("type_checking")
    lines = GENERATED_IMPORTS + [use.statement for use in GENERATED_USES]
    (directory / GENERATED_FILENAME).write_text("\n".join(lines), encoding="utf-8")
    shutil.copy(USES_FILEPATH, directory)
    processes = {
        checker: subprocess.Popen(
            command,
            cwd=PROJECT_DIR,
            env={**os.environ, "MYPYPATH": str(PROJECT_DIR)},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
        )
        for checker, command in {
            "pyright": _get_pyright_command(directory=directory),
            "mypy": _get_mypy_command(directory=directory),
        }.items()
    }
    return {checker: _get_refused_lines(process=process) for checker, process in processes.items()}


def _get_refused_lines(process: subprocess.Popen[str]) -> dict[str, set[int]]:
    output, _ = process.communicate()
    assert process.returncode in (0, 1), output
    refused: dict[str, set[int]] = {USES_FILEPATH.name: set(), GENERATED_FILENAME: set()}
    for filename, line in re.findall(r"(\w+\.py):(\d+):(?:\d+ -)? error:", output):
        refused[filename].add(int(line))
    return refused


@pytest.mark.parametrize("checker", CHECKERS)
@pytest.mark.parametrize("function", _get_functions(), ids=lambda function: function.name)
def test_uses(
    checker_to_refused_lines: dict[str, dict[str, set[int]]],
    checker: str,
    function: ast.FunctionDef,
) -> None:
    refused_lines = checker_to_refused_lines[checker]
    judgement = function.name.split("_")[0]
    assert judgement in ("accepted", "refused")
    for statement in function.body:
        is_refused = bool(_get_lines(statement=statement) & refused_lines[USES_FILEPATH.name])
        assert is_refused == (judgement == "refused"), ast.unparse(statement)


@pytest.mark.parametrize("checker", CHECKERS)
def test_errors_lie_in_refused_uses_alone(
    checker_to_refused_lines: dict[str, dict[str, set[int]]], checker: str
) -> None:
    refused_lines = checker_to_refused_lines[checker]
    lines_of_uses = {
        line
        for function in _get_functions()
        for statement in function.body
        for line in _get_lines(statement=statement)
    }
    assert refused_lines[USES_FILEPATH.name] <= lines_of_uses
    assert all(line > len(GENERATED_IMPORTS) for line in refused_lines[GENERATED_FILENAME])


@pytest.mark.parametrize("checker", CHECKERS)
@pytest.mark.parametrize(
    "line, use",
    list(enumerate(GENERATED_USES, start=len(GENERATED_IMPORTS) + 1)),
    ids=[use.name for use in GENERATED_USES],
)
def test_uses_of_every_method(
    checker_to_refused_lines: dict[str, dict[str, set[int]]],
    checker: str,
    line: int,
    use: GeneratedUse,
) -> None:
    refused_lines = checker_to_refused_lines[checker]
    is_accepted = line not in refused_lines[GENERATED_FILENAME]
    assert is_accepted == use.is_accepted, use.statement
