from collections.abc import Mapping

import numpy as np

from artifact_core._base.typing.artifact_result import Array


class ArrayStacker:
    @staticmethod
    def stack(number_to_array: Mapping[int, Array], n_columns: int) -> Array:
        ls_numbered = [
            np.column_stack([np.full(shape=len(array), fill_value=number, dtype=float), array])
            for number, array in number_to_array.items()
        ]
        return np.vstack([np.empty(shape=(0, n_columns + 1)), *ls_numbered])

    @staticmethod
    def select(arr_stacked: Array, number: int) -> Array:
        return arr_stacked[arr_stacked[:, 0] == number, 1:]
