from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
import pytest
from artifact_core.table_comparison import TabularDataSpec
from artifact_core.table_comparison.spi import TableComparisonArtifactResources
from artifact_experiment.tracking import DataSplit
from artifact_torch._base.components.routines.routine import RoutineResources
from artifact_torch.table_comparison import TableComparisonRoutineData, TableSynthesizer
from pytest_mock import MockerFixture

from tests._support.artifact_plans import MeanJuxtapositionPlan
from tests._support.routines import JuxtapositionRoutine
from tests._support.synthesizer import ConstantSynthesizer, RowCount


class TrainOnlyRoutine(JuxtapositionRoutine):
    @classmethod
    def _get_artifact_plan(cls, data_split: DataSplit) -> type[MeanJuxtapositionPlan] | None:
        return MeanJuxtapositionPlan if data_split is DataSplit.TRAIN else None


class TrainPeriodOnlyRoutine(JuxtapositionRoutine):
    @classmethod
    def _get_period(cls, data_split: DataSplit) -> int | None:
        return 1 if data_split is DataSplit.TRAIN else None


class DueSplitsRoutine(JuxtapositionRoutine):
    @property
    def due_splits(self) -> Sequence[DataSplit]:
        return self._due_splits

    def _generate_artifact_resources(
        self, model: TableSynthesizer[Any, Any, RowCount], data_splits: Sequence[DataSplit]
    ) -> Mapping[DataSplit, TableComparisonArtifactResources]:
        self._due_splits = data_splits
        return super()._generate_artifact_resources(model=model, data_splits=data_splits)


@pytest.fixture
def df_real() -> pd.DataFrame:
    return pd.DataFrame({"value": [0.0, 1.0, 2.0]})


def build_routine(df_real: pd.DataFrame, data_splits: list[DataSplit]) -> JuxtapositionRoutine:
    return JuxtapositionRoutine.build(
        data={split: TableComparisonRoutineData(df_real=df_real) for split in data_splits},
        data_spec=TabularDataSpec.from_df(df=df_real),
    )


@pytest.mark.parametrize(
    "n_epochs_elapsed, expected",
    [
        (1, {"MEAN_JS_DISTANCE_TRAIN"}),
        (2, {"MEAN_JS_DISTANCE_TRAIN", "MEAN_JS_DISTANCE_VAL"}),
    ],
)
def test_execute_valid(df_real: pd.DataFrame, n_epochs_elapsed: int, expected: set[str]) -> None:
    routine = build_routine(df_real=df_real, data_splits=[DataSplit.TRAIN, DataSplit.VALIDATION])
    routine.execute(
        resources=RoutineResources(model=ConstantSynthesizer(), n_epochs_elapsed=n_epochs_elapsed)
    )
    assert set(routine.scores) == expected


def test_execute_valid_with_plan_for_one_split(df_real: pd.DataFrame) -> None:
    routine = TrainOnlyRoutine.build(
        data={DataSplit.TRAIN: TableComparisonRoutineData(df_real=df_real)},
        data_spec=TabularDataSpec.from_df(df=df_real),
    )
    routine.execute(resources=RoutineResources(model=ConstantSynthesizer(), n_epochs_elapsed=1))
    assert set(routine.scores) == {"MEAN_JS_DISTANCE_TRAIN"}


def test_clear_cache_valid(df_real: pd.DataFrame) -> None:
    routine = build_routine(df_real=df_real, data_splits=[DataSplit.TEST])
    routine.execute(resources=RoutineResources(model=ConstantSynthesizer(), n_epochs_elapsed=1))
    assert set(routine.scores) == {"MEAN_JS_DISTANCE_TEST"}
    routine.clear_cache()
    assert routine.scores == {}


@pytest.mark.parametrize("routine_class", [TrainOnlyRoutine, TrainPeriodOnlyRoutine])
def test_execute_valid_with_inactive_split(
    df_real: pd.DataFrame, routine_class: type[JuxtapositionRoutine]
) -> None:
    routine = routine_class.build(
        data={
            split: TableComparisonRoutineData(df_real=df_real)
            for split in [DataSplit.TRAIN, DataSplit.TEST]
        },
        data_spec=TabularDataSpec.from_df(df=df_real),
    )
    routine.execute(resources=RoutineResources(model=ConstantSynthesizer(), n_epochs_elapsed=1))
    assert set(routine.scores) == {"MEAN_JS_DISTANCE_TRAIN"}


def test_execute_valid_when_no_split_is_due(mocker: MockerFixture, df_real: pd.DataFrame) -> None:
    model = ConstantSynthesizer()
    generate = mocker.spy(model, "generate")
    routine = build_routine(df_real=df_real, data_splits=[DataSplit.VALIDATION])
    routine.execute(resources=RoutineResources(model=model, n_epochs_elapsed=1))
    generate.assert_not_called()
    assert routine.scores == {}


@pytest.mark.parametrize(
    "n_epochs_elapsed, expected",
    [
        (1, [DataSplit.TEST, DataSplit.TRAIN]),
        (2, [DataSplit.TEST, DataSplit.VALIDATION, DataSplit.TRAIN]),
    ],
)
def test_execute_valid_generates_resources_of_due_splits_in_order_of_data(
    df_real: pd.DataFrame, n_epochs_elapsed: int, expected: list[DataSplit]
) -> None:
    routine = DueSplitsRoutine.build(
        data={
            split: TableComparisonRoutineData(df_real=df_real)
            for split in [DataSplit.TEST, DataSplit.VALIDATION, DataSplit.TRAIN]
        },
        data_spec=TabularDataSpec.from_df(df=df_real),
    )
    routine.execute(
        resources=RoutineResources(model=ConstantSynthesizer(), n_epochs_elapsed=n_epochs_elapsed)
    )
    assert routine.due_splits == expected
