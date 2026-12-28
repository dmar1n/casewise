"""Loading the settings and logging configuration of the application."""

import json
import logging
import logging.config
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pydantic
import pydantic_settings

from casewise import exceptions, models

DEFAULT_CONFIG_PATH: Final = Path("config/config.json")
_FALLBACK_LOG_FORMAT: Final = "%(asctime)s %(message)s"


class Settings(pydantic_settings.BaseSettings):
    """All settings of the application, in the sections of the JSON file.

    Environment variables name the section and the setting, for example
    ``CASEWISE_TRAINING__ORDER``. Use `load_settings` to read a file as well.

    Attributes:
        model_config: Pydantic configuration for loading and validating settings.
        preparation: How to divide a raw text.
        training: Settings that affect the trained model.
        optimisation: Values to try when looking for the best training settings.
        resources: Machine resources used for preparing and training.
        inference: Settings for using a model.
    """

    model_config = pydantic_settings.SettingsConfigDict(
        env_prefix="CASEWISE_", env_nested_delimiter="__", json_file_encoding="utf-8", extra="forbid", frozen=True
    )

    preparation: models.PreparationConfig = models.PreparationConfig()
    training: models.TrainingConfig = models.TrainingConfig()
    optimisation: models.SearchSpace = models.SearchSpace()
    resources: models.ResourceLimits = models.ResourceLimits()
    inference: models.InferenceConfig = models.InferenceConfig()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[pydantic_settings.BaseSettings],
        init_settings: pydantic_settings.PydanticBaseSettingsSource,
        env_settings: pydantic_settings.PydanticBaseSettingsSource,
        dotenv_settings: pydantic_settings.PydanticBaseSettingsSource,
        file_secret_settings: pydantic_settings.PydanticBaseSettingsSource,
    ) -> tuple[pydantic_settings.PydanticBaseSettingsSource, ...]:
        """Return the sources to read, from the highest to the lowest priority.

        Args:
            settings_cls: Settings class being configured.
            init_settings: Source of explicitly supplied values.
            env_settings: Source of environment variables.
            dotenv_settings: Source of dotenv values, which is not used.
            file_secret_settings: Source of file secrets, which is not used.

        Returns:
            Settings sources in priority order.
        """
        return (init_settings, env_settings, pydantic_settings.JsonConfigSettingsSource(settings_cls))


def load_settings(path: Path | None = None, overrides: Mapping[str, Mapping[str, object]] | None = None) -> Settings:
    """Read the settings file and combine it with the other sources.

    For each setting, the first source that contains it wins: overrides, environment
    variables, the file, and finally the built-in default.

    Args:
        path: JSON file to read. By default `DEFAULT_CONFIG_PATH` in the current
            directory is read if it exists.
        overrides: Values by section and setting name.

    Returns:
        Validated application settings.

    Raises:
        exceptions.ConfigurationError: If the file is missing or settings are invalid.
    """
    # The JSON source ignores missing files, which would hide a misspelled path.
    if path is not None and not path.is_file():
        raise exceptions.ConfigurationError(f"There is no settings file at {path}")
    config_path = path or DEFAULT_CONFIG_PATH

    class FileSettings(Settings):
        """Settings bound to one file, because the path is part of the class.

        Attributes:
            model_config: Pydantic configuration using the selected JSON file.
        """

        model_config = pydantic_settings.SettingsConfigDict(json_file=config_path)

    try:
        return FileSettings.model_validate(overrides or {})
    except pydantic.ValidationError as error:
        problems = "; ".join(
            ": ".join(filter(None, (".".join(map(str, item["loc"])), item["msg"]))) for item in error.errors()
        )
        raise exceptions.ConfigurationError(f"Invalid settings (settings file: {config_path}): {problems}") from error


def configure_logging(path: Path | None = None) -> None:
    """Set up logging for the whole process from a JSON file.

    The file uses the schema of `logging.config.dictConfig`, which can import and call
    any Python object. Only use files you trust.

    Args:
        path: JSON file to read. Without it, no file is read, and messages from level
            INFO go to standard error.

    Raises:
        exceptions.ConfigurationError: If the given file does not exist or is not a
            valid logging configuration.
    """
    if path is None:
        logging.basicConfig(level=logging.INFO, format=_FALLBACK_LOG_FORMAT)
        return
    try:
        logging.config.dictConfig(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError as error:
        raise exceptions.ConfigurationError(f"There is no logging configuration at {path}") from error
    except (ValueError, TypeError, AttributeError, ImportError) as error:
        raise exceptions.ConfigurationError(f"Invalid logging configuration in {path}: {error}") from error
