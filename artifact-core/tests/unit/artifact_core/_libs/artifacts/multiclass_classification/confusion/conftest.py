from collections.abc import Hashable, Mapping

import pytest


@pytest.fixture
def true() -> Mapping[Hashable, int]:
    return {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 2}


@pytest.fixture
def predicted() -> Mapping[Hashable, int]:
    return {5: 2, 4: 2, 3: 1, 2: 1, 1: 0, 0: 0}
