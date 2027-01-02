import pandas as pd

from artifact_core._base.typing.artifact_result import ScoreCollection
from artifact_core._libs.artifacts.table_comparison.js.calculator import JSDistanceCalculator
from artifact_core.table_comparison._artifacts.base import TableComparisonScoreCollection
from artifact_core.table_comparison._hyperparams.score_collections.js import (
    JSDistanceScoresHyperparams,
)
from artifact_core.table_comparison._registries.score_collections import (
    TableComparisonScoreCollectionRegistry,
)
from artifact_core.table_comparison._types.score_collections import (
    TableComparisonScoreCollections,
)


@TableComparisonScoreCollectionRegistry.register_artifact(
    artifact_type=TableComparisonScoreCollections.JS_DISTANCE
)
class JSDistanceScores(TableComparisonScoreCollection[JSDistanceScoresHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> ScoreCollection:
        dict_js = JSDistanceCalculator.compute_dict_js(
            df_real=dataset_real,
            df_synthetic=dataset_synthetic,
            cts_features=self._resource_spec.cts_features,
            cat_features=self._resource_spec.cat_features,
            cat_unique_map=self._resource_spec.cat_unique_map,
            n_bins_cts_histogram=self._hyperparams.n_bins_cts_histogram,
            categorical_only=self._hyperparams.categorical_only,
        )
        return dict_js
