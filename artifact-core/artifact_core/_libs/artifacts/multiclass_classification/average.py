from enum import Enum
from typing import Literal

ClassAverageLiteral = Literal["MACRO", "WEIGHTED", "MICRO"]


class ClassAverage(Enum):
    MACRO = "macro"  # every class counts the same
    WEIGHTED = "weighted"  # a class counts as much as it has items
    MICRO = "micro"  # every decision on one item and one class counts the same
