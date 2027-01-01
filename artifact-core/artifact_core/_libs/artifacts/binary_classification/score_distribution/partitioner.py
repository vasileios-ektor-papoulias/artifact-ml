from enum import Enum
from typing import Literal

import numpy as np

BinarySampleSplitLiteral = Literal["ALL", "POSITIVE", "NEGATIVE"]


class BinarySampleSplit(Enum):
    ALL = "ALL"
    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"


class BinarySamplePartitioner:
    @staticmethod
    def partition(
        y_true_bin: list[bool],
        y_prob: list[float],
        split: BinarySampleSplit,
    ) -> np.ndarray:
        y_true_arr = np.array(y_true_bin, dtype=bool)
        y_prob_arr = np.array(y_prob, dtype=float)
        if split is BinarySampleSplit.ALL:
            return y_prob_arr
        elif split is BinarySampleSplit.POSITIVE:
            return y_prob_arr[y_true_arr]
        elif split is BinarySampleSplit.NEGATIVE:
            return y_prob_arr[~y_true_arr]
        else:
            raise ValueError(f"Unsupported split type: {split}")
