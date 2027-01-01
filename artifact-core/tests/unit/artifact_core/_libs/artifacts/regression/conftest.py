from collections.abc import Hashable, Mapping

import pytest


@pytest.fixture
def true() -> Mapping[Hashable, float]:
    return {0: 1.0, 1: 2.0, 2: 4.0, 3: 5.0}


@pytest.fixture
def predicted() -> Mapping[Hashable, float]:
    return {3: 7.0, 2: 3.0, 1: 2.0, 0: 2.0}
