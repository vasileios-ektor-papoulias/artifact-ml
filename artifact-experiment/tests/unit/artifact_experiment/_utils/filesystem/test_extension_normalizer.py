import pytest
from artifact_experiment._utils.filesystem.extension_normalizer import ExtensionNormalizer


@pytest.mark.parametrize("extension, expected", [("csv", ".csv"), (".csv", ".csv"), ("", ".")])
def test_normalize_valid(extension: str, expected: str) -> None:
    assert ExtensionNormalizer.normalize(extension=extension) == expected
