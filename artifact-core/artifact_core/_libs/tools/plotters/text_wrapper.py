import textwrap


class TextWrapper:
    _max_line_length = 45

    @classmethod
    def wrap(cls, text: str) -> str:
        if len(text) <= cls._max_line_length:
            return text
        return textwrap.fill(text=text, width=cls._max_line_length)
