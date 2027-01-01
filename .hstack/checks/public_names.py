import argparse
import ast
import re
import sys
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = {
    path.name: path
    for path in sorted(ROOT.glob("artifact-*/artifact_*"))
    if (path / "__init__.py").is_file()
}
IMPORT = re.compile(r"^\s*(?:from|import)\s+(artifact_[\w.]+)", re.MULTILINE)


def check_public_packages() -> Iterator[str]:
    for path, parts in get_modules():
        is_public = not any(part.startswith("_") for part in parts)
        if path.name == "__init__.py":
            tree = ast.parse(path.read_text(encoding="utf-8"))
            check_init = check_public_init if is_public else check_internal_init
            yield from check_init(path=path, tree=tree)
        elif is_public:
            yield f"{show(path=path)}: a public module; put an underscore before its name"


def check_imports() -> Iterator[str]:
    for path, _ in get_modules():
        package = path.relative_to(ROOT).parts[1]
        for name in IMPORT.findall(path.read_text(encoding="utf-8")):
            is_own = name.split(".")[0] == package
            if is_own and is_public_location(name=name) and path.name != "__init__.py":
                yield f"{show(path=path)}: imports {name}; import from the defining module"
            if not is_own and is_internal(name=name):
                yield f"{show(path=path)}: imports {name}, which is internal to another package"
    for path in sorted(ROOT.glob("artifact-*/demos/**/*")):
        if path.suffix in {".py", ".ipynb", ".md"} and ".ipynb_checkpoints" not in path.parts:
            text = path.read_text(encoding="utf-8").replace('"', "\n")
            for name in filter(is_internal, IMPORT.findall(text)):
                yield f"{show(path=path)}: imports {name}, which is internal"


def get_modules() -> Iterator[tuple[Path, tuple[str, ...]]]:
    for package in PACKAGES.values():
        for path in sorted(package.rglob("*.py")):
            parts = path.relative_to(package).parts
            yield path, parts[:-1] if path.name == "__init__.py" else parts


def check_public_init(path: Path, tree: ast.Module) -> Iterator[str]:
    if not tree.body:
        return
    exported = get_exported_names(tree=tree)
    if exported is None:
        yield f"{show(path=path)}: has no __all__"
        return
    imported = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    for name in sorted(exported - imported):
        yield f"{show(path=path)}: exports {name}, which it does not import"
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and not node.name.startswith("_"):
            yield f"{show(path=path)}: defines {node.name}; define it in an internal module"


def check_internal_init(path: Path, tree: ast.Module) -> Iterator[str]:
    if tree.body:
        yield f"{show(path=path)}: the __init__.py of an internal package is empty"


def get_exported_names(tree: ast.Module) -> set[str] | None:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
        ):
            return set(ast.literal_eval(node.value))
    return None


def is_internal(name: str) -> bool:
    return any(part.startswith("_") for part in name.split("."))


def is_public_location(name: str) -> bool:
    return name.split(".")[0] in PACKAGES and not is_internal(name=name)


def show(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


CHECKS = {"packages": check_public_packages, "imports": check_imports}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("check", choices=CHECKS)
    messages = sorted(set(CHECKS[parser.parse_args().check]()))
    print("\n".join(messages))
    sys.exit(1 if messages else 0)
