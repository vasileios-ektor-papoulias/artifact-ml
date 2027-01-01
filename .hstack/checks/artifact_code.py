import ast
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "artifact-core" / "artifact_core"
ARTIFACTS = PACKAGE / "_libs" / "artifacts"
SHARED = "shared"
PREFIX = "artifact_core._libs.artifacts."


def check_artifact_code() -> Iterator[str]:
    toolkits = get_toolkits()
    shared_to_users: dict[str, set[str]] = {name: set() for name in get_shared_folders()}
    for path, owner in get_owned_modules(toolkits=toolkits):
        for folder, *parts in get_imported_parts(path=path):
            if folder == SHARED:
                shared_to_users.setdefault(parts[0], set()).add(owner)
            elif folder in toolkits and folder != owner.split("/")[0]:
                yield f"{show(path=path)}: imports the code of {folder}; move it to {SHARED}/"
    for name in sorted(shared_to_users):
        users = find_toolkits(name=name, shared_to_users=shared_to_users)
        if len(users) < 2:
            yield (
                f"{show(path=ARTIFACTS / SHARED / name)}: used by "
                f"{', '.join(users) or 'no toolkit'}; only what two toolkits use is shared"
            )


def get_toolkits() -> set[str]:
    return {path.parent.name for path in PACKAGE.glob("[a-z]*/_artifacts")}


def get_shared_folders() -> list[str]:
    return [path.parent.name for path in (ARTIFACTS / SHARED).glob("*/__init__.py")]


def get_owned_modules(toolkits: set[str]) -> Iterator[tuple[Path, str]]:
    for toolkit in sorted(toolkits):
        for folder in (PACKAGE / toolkit, ARTIFACTS / toolkit):
            for path in sorted(folder.rglob("*.py")):
                yield path, toolkit
    for name in get_shared_folders():
        for path in sorted((ARTIFACTS / SHARED / name).rglob("*.py")):
            yield path, f"{SHARED}/{name}"


def get_imported_parts(path: Path) -> Iterator[list[str]]:
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [f"{node.module}.{alias.name}" for alias in node.names]
        for name in names:
            if name.startswith(PREFIX):
                yield name.removeprefix(PREFIX).split(".")


def find_toolkits(name: str, shared_to_users: Mapping[str, set[str]]) -> list[str]:
    toolkits: set[str] = set()
    seen = {name}
    to_visit = [name]
    while to_visit:
        for user in shared_to_users[to_visit.pop()]:
            folder, _, shared_name = user.partition("/")
            if folder != SHARED:
                toolkits.add(folder)
            elif shared_name not in seen:
                seen.add(shared_name)
                to_visit.append(shared_name)
    return sorted(toolkits)


def show(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


if __name__ == "__main__":
    messages = sorted(set(check_artifact_code()))
    print("\n".join(messages))
    sys.exit(1 if messages else 0)
