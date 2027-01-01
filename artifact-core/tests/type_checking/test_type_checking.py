import ast
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from importlib.resources import files
from pathlib import Path
from typing import NamedTuple

import pytest

PROJECT_DIR = Path(__file__).parents[2]
USES_FILEPATH = Path(__file__).parent / "uses.py"


class EngineMethods(NamedTuple):
    engine: str
    prefix: str
    inputs: dict[str, str]


ENGINE_METHODS = [
    EngineMethods(engine="ToolkitEngine", prefix="", inputs={"resources": "ToolkitResources"}),
    EngineMethods(
        engine="ToolkitDatasetComparisonEngine",
        prefix="dataset_comparison_",
        inputs={"dataset_real": "ToolkitResources", "dataset_synthetic": "ToolkitResources"},
    ),
    EngineMethods(
        engine="ToolkitClassificationEngine",
        prefix="classification_",
        inputs={
            "true_class_store": "BinaryClassStore",
            "classification_results": "BinaryClassificationResults",
        },
    ),
    EngineMethods(
        engine="ToolkitBinaryClassificationEngine",
        prefix="binary_classification_",
        inputs={
            "true": "Mapping[Hashable, str]",
            "predicted": "Mapping[Hashable, str]",
            "probs_pos": "Mapping[Hashable, float]",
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
    method = f"produce_{methods.prefix}{modality}"
    parameters = ", ".join(f"{name}: {annotation}" for name, annotation in methods.inputs.items())
    inputs = ", ".join(f"{name}={name}" for name in methods.inputs)
    member = f"Toolkit{result}Type.MEAN"
    other_member = f"Toolkit{'Array' if modality == 'plot' else 'Plot'}Type.MEAN"
    for name, artifact_type, hyperparams, is_accepted in [
        ("member", member, None, True),
        ("member_with_hyperparams", member, MEAN, True),
        ("string", "'CUSTOM'", None, True),
        ("string_with_hyperparams", "'CUSTOM'", MEAN, True),
        ("string_with_mapping", "'CUSTOM'", MAPPING, True),
        ("member_with_hyperparams_of_another_artifact", member, SPREAD, False),
        ("member_with_mapping", member, MAPPING, False),
        ("member_of_another_artifact_type", other_member, None, False),
        ("member_of_another_artifact_type_with_hyperparams", other_member, MEAN, False),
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


GENERATED_IMPORTS = [
    "from typing import Hashable, Mapping, assert_type",
    "from artifact_core._libs.resources.binary_classification.class_store import *",
    "from artifact_core._libs.resources.binary_classification.classification_results import *",
    "from artifact_core.typing import *",
    "from tests.type_checking.toolkit import *",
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


@pytest.fixture(scope="module")
def refused_lines(tmp_path_factory: pytest.TempPathFactory) -> dict[str, set[int]]:
    directory = tmp_path_factory.mktemp("type_checking")
    generated_filepath = directory / "generated_uses.py"
    lines = GENERATED_IMPORTS + [use.statement for use in GENERATED_USES]
    generated_filepath.write_text("\n".join(lines), encoding="utf-8")
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--config-file=",
            f"--cache-dir={directory / 'cache'}",
            "--explicit-package-bases",
            "--follow-imports=silent",
            "--ignore-missing-imports",
            "--no-pretty",
            str(USES_FILEPATH),
            str(generated_filepath),
        ],
        cwd=PROJECT_DIR,
        env={**os.environ, "MYPYPATH": str(PROJECT_DIR)},
        capture_output=True,
        text=True,
    )
    assert process.returncode in (0, 1), process.stdout + process.stderr
    refused: dict[str, set[int]] = {USES_FILEPATH.name: set(), generated_filepath.name: set()}
    for filename, line in re.findall(r"(\w+\.py):(\d+): error:", process.stdout):
        refused[filename].add(int(line))
    return refused


@pytest.mark.unit
@pytest.mark.parametrize("function", _get_functions(), ids=lambda function: function.name)
def test_uses(refused_lines: dict[str, set[int]], function: ast.FunctionDef):
    judgement = function.name.split("_")[0]
    assert judgement in ("accepted", "refused")
    for statement in function.body:
        is_refused = bool(_get_lines(statement=statement) & refused_lines[USES_FILEPATH.name])
        assert is_refused == (judgement == "refused"), ast.unparse(statement)


@pytest.mark.unit
def test_errors_lie_in_refused_uses_alone(refused_lines: dict[str, set[int]]):
    lines_of_uses = {
        line
        for function in _get_functions()
        for statement in function.body
        for line in _get_lines(statement=statement)
    }
    assert refused_lines[USES_FILEPATH.name] <= lines_of_uses
    assert all(line > len(GENERATED_IMPORTS) for line in refused_lines["generated_uses.py"])


@pytest.mark.unit
@pytest.mark.parametrize(
    "line, use",
    list(enumerate(GENERATED_USES, start=len(GENERATED_IMPORTS) + 1)),
    ids=[use.name for use in GENERATED_USES],
)
def test_uses_of_every_method(refused_lines: dict[str, set[int]], line: int, use: GeneratedUse):
    is_accepted = line not in refused_lines["generated_uses.py"]
    assert is_accepted == use.is_accepted, use.statement


@pytest.mark.unit
def test_package_is_marked_as_typed():
    assert files("artifact_core").joinpath("py.typed").is_file()
