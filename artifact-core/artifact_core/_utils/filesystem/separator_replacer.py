import os
from pathlib import Path


class SeparatorReplacer:
    @staticmethod
    def replace_separator(path: Path | str, new: str) -> str:
        path_str = str(path) if isinstance(path, Path) else path
        return path_str.replace(os.sep, new)
