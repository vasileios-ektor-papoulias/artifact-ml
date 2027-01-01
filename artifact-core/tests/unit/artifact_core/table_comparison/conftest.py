import pandas as pd
import pytest
from artifact_core._libs.resource_specs.table_comparison.protocol import TabularDataSpecProtocol

from tests._support.table_comparison.data import (
    build_df_real,
    build_df_synthetic,
    build_resource_spec,
)


@pytest.fixture
def resource_spec() -> TabularDataSpecProtocol:
    return build_resource_spec()


@pytest.fixture
def df_real() -> pd.DataFrame:
    return build_df_real()


@pytest.fixture
def df_synthetic() -> pd.DataFrame:
    return build_df_synthetic()
