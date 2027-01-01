import ast
import shutil
from collections.abc import Mapping
from pathlib import Path

import pytest

from tests._support.type_checking import uses
from tests._support.type_checking.checkers import RefusedLines, TypeChecker, check_types
from tests._support.type_checking.functions import get_functions, get_lines
from tests._support.type_checking.generated_uses import (
    GENERATED_IMPORTS,
    GENERATED_USES,
    GeneratedUse,
)

GENERATED_FILENAME = "generated_uses.py"
USES_FILEPATH = Path(uses.__file__)
FUNCTIONS = get_functions(filepath=USES_FILEPATH)


@pytest.fixture(scope="module")
def checker_to_refused_lines(
    tmp_path_factory: pytest.TempPathFactory,
) -> Mapping[TypeChecker, RefusedLines]:
    directory = tmp_path_factory.mktemp("type_checking")
    lines = GENERATED_IMPORTS + [use.statement for use in GENERATED_USES]
    (directory / GENERATED_FILENAME).write_text(data="\n".join(lines), encoding="utf-8")
    shutil.copy(src=USES_FILEPATH, dst=directory)
    return check_types(directory=directory)


@pytest.mark.parametrize("checker", list(TypeChecker))
@pytest.mark.parametrize("function", FUNCTIONS, ids=lambda function: function.name)
def test_uses(
    checker_to_refused_lines: Mapping[TypeChecker, RefusedLines],
    checker: TypeChecker,
    function: ast.FunctionDef,
) -> None:
    refused_lines = checker_to_refused_lines[checker]
    judgement = function.name.split("_")[0]
    assert judgement in ("accepted", "refused")
    for statement in function.body:
        is_refused = bool(get_lines(statement=statement) & refused_lines[USES_FILEPATH.name])
        assert is_refused == (judgement == "refused"), ast.unparse(statement)


@pytest.mark.parametrize("checker", list(TypeChecker))
def test_errors_lie_in_refused_uses_alone(
    checker_to_refused_lines: Mapping[TypeChecker, RefusedLines], checker: TypeChecker
) -> None:
    refused_lines = checker_to_refused_lines[checker]
    lines_of_uses = {
        line
        for function in FUNCTIONS
        for statement in function.body
        for line in get_lines(statement=statement)
    }
    assert refused_lines[USES_FILEPATH.name] <= lines_of_uses
    assert all(line > len(GENERATED_IMPORTS) for line in refused_lines[GENERATED_FILENAME])


@pytest.mark.parametrize("checker", list(TypeChecker))
@pytest.mark.parametrize(
    "line, use",
    list(enumerate(GENERATED_USES, start=len(GENERATED_IMPORTS) + 1)),
    ids=[use.name for use in GENERATED_USES],
)
def test_uses_of_every_method(
    checker_to_refused_lines: Mapping[TypeChecker, RefusedLines],
    checker: TypeChecker,
    line: int,
    use: GeneratedUse,
) -> None:
    refused_lines = checker_to_refused_lines[checker]
    is_accepted = line not in refused_lines[GENERATED_FILENAME]
    assert is_accepted == use.is_accepted, use.statement
