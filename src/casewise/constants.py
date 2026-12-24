"""Constants shared across the package.

Values that users may change belong to the models in `casewise.models`. The IDs and
sizes here are part of the model format.
"""

from typing import Final

MODEL_FORMAT_VERSION: Final = 3
# Version 1 had no smoothing setting. The default stands for what it always did.
READABLE_FORMAT_VERSIONS: Final = (1, 2, 3)
RARE_WORDS_FORMAT_VERSION: Final = 3
"""First version that remembers the casing of rare words."""

# Three IDs of 21 bits fit in one unsigned 64-bit integer.
WORD_ID_BITS: Final = 21
MAX_WORD_IDS: Final = 1 << WORD_ID_BITS
MAX_ORDER: Final = 3

# IDs below FIRST_WORD_ID stand for groups of words, not for single words.
UNKNOWN_LOWER_ID: Final = 0
UNKNOWN_TITLE_ID: Final = 1
UNKNOWN_UPPER_ID: Final = 2
UNKNOWN_MIXED_ID: Final = 3
UNKNOWN_CASELESS_ID: Final = 4
NUMBER_ID: Final = 5
FIRST_WORD_ID: Final = 6
MAX_VOCABULARY_SIZE: Final = MAX_WORD_IDS - FIRST_WORD_ID

# Marks a missing token: before a line starts, or between separate runs.
NO_WORD_ID: Final = -1

# Files written by `casewise.prepare`.
TRAINING_FILE: Final = "train.txt.zst"
VALIDATION_FILE: Final = "validation.txt.zst"
TEST_FILE: Final = "test.txt.zst"

DEFAULT_BLOCK_SIZE: Final = 16 * 1024 * 1024
DEFAULT_LINES_PER_BATCH: Final = 256
