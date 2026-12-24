"""Train truecasing models for any language with casing, and use them."""

import logging

from casewise.config import Settings, load_settings
from casewise.evaluation import ClassScore, EvaluationReport, evaluate
from casewise.exceptions import (
    CasewiseError,
    ConfigurationError,
    CorpusError,
    MissingDependencyError,
    ModelFormatError,
)
from casewise.models import (
    InferenceConfig,
    PreparationConfig,
    ResourceLimits,
    SearchSpace,
    TrainingConfig,
)
from casewise.optimise import OptimisationReport, Trial, optimise
from casewise.preparation import PreparationReport, prepare
from casewise.tokenization import Tokenizer, UnicodeTokenizer
from casewise.training import train
from casewise.truecaser import Truecaser

__all__ = [
    "CasewiseError",
    "ClassScore",
    "ConfigurationError",
    "CorpusError",
    "EvaluationReport",
    "InferenceConfig",
    "MissingDependencyError",
    "ModelFormatError",
    "OptimisationReport",
    "PreparationConfig",
    "PreparationReport",
    "ResourceLimits",
    "SearchSpace",
    "Settings",
    "Tokenizer",
    "TrainingConfig",
    "Trial",
    "Truecaser",
    "UnicodeTokenizer",
    "evaluate",
    "load_settings",
    "optimise",
    "prepare",
    "train",
]

logging.getLogger("casewise").addHandler(logging.NullHandler())
