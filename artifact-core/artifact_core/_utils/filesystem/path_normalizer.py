from pathlib import Path
from typing import overload


class PathResolver:
    @overload
    @staticmethod
    def resolve(path: Path | str) -> str: ...

    @overload
    @staticmethod
    def resolve(path: None) -> None: ...

    @staticmethod
    def resolve(path: Path | str | None) -> str | None:
        if path is not None:
            return str(Path(path).resolve())
        return None
