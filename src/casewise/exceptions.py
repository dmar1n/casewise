"""Errors raised by the library."""


class CasewiseError(Exception):
    """Base class for every error specific to this library."""


class ConfigurationError(CasewiseError):
    """The settings are missing, unreadable or invalid."""


class CorpusError(CasewiseError):
    """The training corpus cannot be read or contains nothing to learn from."""


class MissingDependencyError(CasewiseError):
    """An optional package that is needed for this task is not installed."""


class ModelFormatError(CasewiseError):
    """A saved model is missing, damaged or incompatible."""
