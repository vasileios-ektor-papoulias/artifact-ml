import re
from collections.abc import Iterable, Mapping


class SafeNameFormatter:
    _forbidden_in_file_names = r'[<>:"/\\|?*\x00-\x1f]'
    _replacement = "_"
    _max_length = 100

    @classmethod
    def format_all(
        cls, names: Iterable[str], forbidden_characters: str = _forbidden_in_file_names
    ) -> Mapping[str, str]:
        ls_names = list(names)
        name_to_safe = {
            name: cls._replace_forbidden(name=name, forbidden_characters=forbidden_characters)
            for name in ls_names
        }
        # Names that stay as they are go first, so that no other name takes their place.
        ls_names.sort(key=lambda name: name_to_safe[name] != name)
        taken: set[str] = set()
        for name in ls_names:
            name_to_safe[name] = cls._make_distinct(name=name_to_safe[name], taken=taken)
            taken.add(name_to_safe[name].casefold())
        return name_to_safe

    @classmethod
    def _replace_forbidden(cls, name: str, forbidden_characters: str) -> str:
        safe_name = re.sub(pattern=forbidden_characters, repl=cls._replacement, string=name)
        return safe_name[: cls._max_length] or cls._replacement

    @classmethod
    def _make_distinct(cls, name: str, taken: set[str]) -> str:
        # Some file systems do not tell upper from lower case.
        candidate, number = name, 1
        while candidate.casefold() in taken:
            number += 1
            candidate = f"{name}{cls._replacement}{number}"
        return candidate
