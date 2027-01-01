import pandas as pd
from artifact_core.table_comparison import TableComparisonEngine, TabularDataSpec
from demos.table_comparison.custom_artifacts.custom_score import CustomScores


def test_custom_score() -> None:
    df = pd.DataFrame({"feature": [1.0, 2.0]})
    resource_spec = TabularDataSpec.from_df(df=df, cts_features=["feature"], cat_features=[])
    engine = TableComparisonEngine.build(resource_spec=resource_spec)
    score = engine.produce_dataset_comparison_score(
        score_type=CustomScores.CUSTOM_SCORE, dataset_real=df, dataset_synthetic=df
    )
    assert score == 0
