import numpy as np

from artifact_core._base.typing.artifact_result import Array


class SpreadCalculator:
    _relative_rounding_error = 1e-12

    @classmethod
    def is_constant(cls, values: Array, magnitude: float | None = None) -> bool:
        # Differences of large numbers carry the rounding error of those numbers: their magnitude.
        if magnitude is None:
            magnitude = float(np.abs(values).max())
        spread = float(values.max() - values.min())
        return spread <= cls.compute_rounding_error(magnitude=magnitude)

    @classmethod
    def compute_rounding_error(cls, magnitude: float) -> float:
        return cls._relative_rounding_error * magnitude
