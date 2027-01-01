from dataclasses import dataclass


@dataclass(frozen=True)
class BinarySpecParams:
    label_name: str
    class_names: tuple[str, str]
    positive_class: str
    negative_class: str
