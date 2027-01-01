import ast
import shutil
from collections.abc import Mapping
from pathlib import Path

import pytest

from tests._support.type_checking import uses
from tests._support.type_checking.checkers import RefusedLines, TypeChecker, check_types
from tests._support.type_checking.functions import get_functions, get_lines

USES_FILEPATH = Path(uses.__file__)
FUNCTIONS = get_functions(filepath=USES_FILEPATH)


@pytest.fixture(scope="module")
def checker_to_refused_lines(
    tmp_path_factory: pytest.TempPathFactory,
) -> Mapping[TypeChecker, RefusedLines]:
    directory = tmp_path_factory.mktemp(basename="type_checking")
    shutil.copy(src=USES_FILEPATH, dst=directory)
    return check_types(directory=directory)


@pytest.mark.parametrize("checker", list(TypeChecker))
@pytest.mark.parametrize("function", FUNCTIONS, ids=lambda function: function.name)
def test_uses(
    checker_to_refused_lines: Mapping[TypeChecker, RefusedLines],
    checker: TypeChecker,
    function: ast.FunctionDef,
) -> None:
    refused_lines = checker_to_refused_lines[checker][USES_FILEPATH.name]
    judgement = function.name.split(sep="_")[0]
    assert judgement in ("accepted", "refused")
    for statement in function.body:
        is_refused = bool(get_lines(statement=statement) & refused_lines)
        assert is_refused == (judgement == "refused"), ast.unparse(ast_obj=statement)


@pytest.mark.parametrize("checker", list(TypeChecker))
def test_errors_lie_in_refused_uses_alone(
    checker_to_refused_lines: Mapping[TypeChecker, RefusedLines], checker: TypeChecker
) -> None:
    lines_of_uses = {
        line
        for function in FUNCTIONS
        for statement in function.body
        for line in get_lines(statement=statement)
    }
    assert checker_to_refused_lines[checker][USES_FILEPATH.name] <= lines_of_uses
