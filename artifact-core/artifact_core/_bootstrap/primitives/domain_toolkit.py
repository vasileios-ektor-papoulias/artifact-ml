from enum import Enum
from pathlib import Path


class DomainToolkit(Enum):
    TABLE_COMPARISON = "TABLE_COMPARISON"
    BINARY_CLASSIFICATION = "BINARY_CLASSIFICATION"
    MULTICLASS_CLASSIFICATION = "MULTICLASS_CLASSIFICATION"
    REGRESSION = "REGRESSION"

    @property
    def toolkit_name(self) -> str:
        return self.value.lower()

    @property
    def package_root(self) -> Path:
        return Path(__file__).parent.parent.parent

    @property
    def toolkit_root(self) -> Path:
        return self.package_root / self.toolkit_name

    @property
    def native_artifacts_dir(self) -> Path:
        return self.toolkit_root / "_artifacts"

    @property
    def base_config_filepath(self) -> Path:
        return self.toolkit_root / "_config" / "raw.json"

    @property
    def config_override_filename(self) -> str:
        return f"{self.toolkit_name}.json"
