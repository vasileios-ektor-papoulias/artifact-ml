import ast
from pathlib import Path


def get_functions(filepath: Path) -> list[ast.FunctionDef]:
    module = ast.parse(source=filepath.read_text(encoding="utf-8"))
    return [node for node in module.body if isinstance(node, ast.FunctionDef)]


def get_lines(statement: ast.stmt) -> set[int]:
    decorators = statement.decorator_list if isinstance(statement, ast.ClassDef) else []
    nodes: list[ast.stmt | ast.expr] = [statement, *decorators]
    first_line = min(node.lineno for node in nodes)
    assert statement.end_lineno is not None
    return set(range(first_line, statement.end_lineno + 1))
