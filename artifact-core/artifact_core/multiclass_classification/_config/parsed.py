from artifact_core._bootstrap.primitives.domain_toolkit import DomainToolkit
from artifact_core._bootstrap.toolkit_initializer import ToolkitInitializer

CONFIG = ToolkitInitializer.load_toolkit_config(
    domain_toolkit=DomainToolkit.MULTICLASS_CLASSIFICATION
)
