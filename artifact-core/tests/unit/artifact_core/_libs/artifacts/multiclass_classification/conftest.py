from collections.abc import Hashable, Mapping

import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array


@pytest.fixture
def true() -> Mapping[Hashable, int]:
    return {0: 0, 1: 0, 2: 1, 3: 2}


@pytest.fixture
def probs() -> Mapping[Hashable, Array]:
    return {
        3: np.array([0.2, 0.2, 0.6]),
        2: np.array([0.4, 0.5, 0.1]),
        1: np.array([0.3, 0.6, 0.1]),
        0: np.array([0.7, 0.2, 0.1]),
    }
