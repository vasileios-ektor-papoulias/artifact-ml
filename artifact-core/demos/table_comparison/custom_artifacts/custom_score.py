import pandas as pd
from artifact_core.spi.artifact import NoArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactCatalog
from artifact_core.table_comparison import TableComparisonScoreType
from artifact_core.table_comparison.spi import TableComparisonScore, TableComparisonScoreRegistry


class CustomScores(ArtifactCatalog):
    CUSTOM_SCORE = TableComparisonScoreType(hyperparams_class=NoArtifactHyperparams)


@TableComparisonScoreRegistry.register_artifact(artifact_type=CustomScores.CUSTOM_SCORE)
class CustomScore(TableComparisonScore[NoArtifactHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> float:
        _ = dataset_real
        _ = dataset_synthetic
        return 0
