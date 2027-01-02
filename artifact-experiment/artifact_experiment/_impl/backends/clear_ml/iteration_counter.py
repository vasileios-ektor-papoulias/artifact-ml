from collections.abc import Callable
from threading import Lock


class ClearMLIterationCounter:
    def __init__(self) -> None:
        self._dict_path_to_next: dict[str, int] = {}
        self._lock = Lock()

    def claim(self, path: str, get_first: Callable[[], int]) -> int:
        with self._lock:
            iteration = (
                self._dict_path_to_next[path] if path in self._dict_path_to_next else get_first()
            )
            self._dict_path_to_next[path] = iteration + 1
            return iteration
