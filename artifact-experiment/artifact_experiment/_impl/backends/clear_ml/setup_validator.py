import os
from pathlib import Path


class ClearMLSetupValidator:
    _config_path = Path.home() / "clearml.conf"
    _config_file_env_var = "CLEARML_CONFIG_FILE"
    _host_env_var = "CLEARML_API_HOST"
    _access_key_env_var = "CLEARML_API_ACCESS_KEY"
    _secret_key_env_var = "CLEARML_API_SECRET_KEY"

    @classmethod
    def is_configured(cls) -> bool:
        return cls._has_config_file() or cls._has_host_and_credentials()

    @classmethod
    def get_setup_instructions(cls) -> str:
        return (
            "ClearML is not configured.\n"
            "To set it up, do one of these:\n"
            "- Run `clearml-init` in the terminal.\n"
            f"- Set {cls._config_file_env_var} to the path of a configuration file that exists. "
            "ClearML then reads no other.\n"
            f"- Set {cls._host_env_var}, {cls._access_key_env_var} and "
            f"{cls._secret_key_env_var}. A server on your own machine needs all three too.\n"
        )

    @classmethod
    def _has_config_file(cls) -> bool:
        config_file = cls._read_env_var(name=cls._config_file_env_var)
        if config_file:
            return os.path.isfile(path=os.path.expanduser(path=config_file))
        return cls._config_path.is_file()

    @classmethod
    def _has_host_and_credentials(cls) -> bool:
        return all(
            cls._read_env_var(name=name)
            for name in (cls._host_env_var, cls._access_key_env_var, cls._secret_key_env_var)
        )

    @staticmethod
    def _read_env_var(name: str) -> str:
        return os.getenv(key=name, default="").strip()
