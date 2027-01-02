from collections.abc import Iterable


class Previewer:
    _n_shown = 5

    @classmethod
    def preview(cls, items: Iterable[object]) -> str:
        ls_items = list(items)
        return f"{ls_items[: cls._n_shown]}{'...' if len(ls_items) > cls._n_shown else ''}"
