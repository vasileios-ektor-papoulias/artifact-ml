from artifact_experiment._base.components.callbacks.metadata import MetadataExportCallback


class RegressionExportCallback(MetadataExportCallback):
    _metadata_name = "REGRESSION_RESULTS"

    @classmethod
    def _get_metadata_name(cls) -> str:
        return cls._metadata_name
