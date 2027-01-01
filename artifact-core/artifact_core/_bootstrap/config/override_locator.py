from pathlib import Path

from artifact_core._utils.filesystem.directory_locator import DirectoryLocator


class ConfigOverrideLocator:
    _override_dir_name = ".artifact-ml"

    @classmethod
    def find(cls) -> Path | None:
        return DirectoryLocator.find(marker=cls._override_dir_name)
