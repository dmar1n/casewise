"""Example of using casewise from Python: from raw text to a tested model.

Works for any language. The raw text needs correct casing and one sentence per line, as
plain or ``.gz`` files. The settings come from ``config/config.json`` in the
current directory, if it exists.

Example:
    python run_pipeline.py raw.txt --output english
"""

import argparse
import gzip
import itertools
import logging
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import Final, TextIO

import casewise

_LOGGER: Final = logging.getLogger("run_pipeline")
_EXAMPLE_COUNT: Final = 5


class Runner:
    """Runs all steps and keeps everything they create in one directory.

    Attributes:
        data_path: Directory of the prepared text.
        results_path: Directory with the comparison of settings.
        baseline_path: Model trained with the given settings.
        final_path: Model trained with the best settings found. It is a copy of the
            baseline if no other settings were clearly better.
    """

    data_path: Path
    results_path: Path
    baseline_path: Path
    final_path: Path

    def __init__(self, raw_paths: Iterable[Path], output_path: Path, settings: casewise.Settings) -> None:
        """Set up the paths. Nothing is read or written until `run` is called.

        Args:
            raw_paths: Files with the raw text. They are combined and divided again,
                even if they are already divided into training and test files.
            output_path: Directory to create.
            settings: Settings of all steps.
        """
        self.data_path = output_path / "data"
        self.results_path = output_path / "results"
        self.baseline_path = output_path / "baseline.model"
        self.final_path = output_path / "final.model"
        self._raw_paths = list(raw_paths)
        self._output_path = output_path
        self._settings = settings

    def run(self) -> casewise.EvaluationReport:
        """Run all steps in order.

        Returns:
            The scores of the final model on the test text.

        Raises:
            FileExistsError: If the output directory exists.
        """
        # The later steps would only notice this after a long time.
        if self._output_path.exists():
            raise FileExistsError(f"{self._output_path} already exists")

        # Clean the raw text and divide it into training, validation and test files.
        self.prepare()

        # Train with the given settings, only to compare the final model with it at the
        # end. The search for the best settings does not use this model.
        self.train(self._settings.training, self.baseline_path)

        # Train and compare many models. Only their settings and scores are kept.
        best_config = self.find_best_settings()

        # Train again, because the search deletes its models. If the given settings were
        # kept, that would only create the baseline a second time.
        if best_config == self._settings.training:
            shutil.copytree(self.baseline_path, self.final_path)
        else:
            self.train(best_config, self.final_path)

        # Test both models on text that neither the training nor the search has seen.
        # The difference shows what the search has gained.
        self.evaluate(self.baseline_path)
        report = self.evaluate(self.final_path)

        # Show what the final model does with a few sentences.
        self.show_examples(self.final_path)
        return report

    def prepare(self) -> None:
        """Clean the raw text and divide it for training, validation and testing."""
        _LOGGER.info("Preparing %d files", len(self._raw_paths))
        report = casewise.prepare(
            self._raw_paths, self.data_path, self._settings.preparation, limits=self._settings.resources
        )
        _LOGGER.info(
            "Read %d lines; kept %d for training, %d for validation, %d for testing",
            report.lines,
            report.training,
            report.validation,
            report.test,
        )

    def train(self, config: casewise.TrainingConfig, model_path: Path) -> None:
        """Train a model on the prepared text.

        Args:
            config: Settings of the model.
            model_path: Directory to create for the model.
        """
        _LOGGER.info("Training %s", model_path.name)
        casewise.train([self.data_path / "train.txt.gz"], model_path, config, limits=self._settings.resources)

    def find_best_settings(self) -> casewise.TrainingConfig:
        """Compare many settings on the validation text.

        Returns:
            The settings of the most accurate model, or the given settings if chance
            could explain the difference. To choose another model, for example a smaller
            one, see the files in `results_path`.
        """
        _LOGGER.info("Looking for the best settings")
        report = casewise.optimise(
            [self.data_path / "train.txt.gz"],
            [self.data_path / "validation.txt.gz"],
            self.results_path,
            self._settings.optimisation,
            config=self._settings.training,
            limits=self._settings.resources,
        )
        for number, choice in enumerate(report.choices, start=1):
            _LOGGER.info(
                "Choice %d: accuracy %.3f%%%s, %.1f MB, %s",
                number,
                100 * choice.report.accuracy,
                "*" if choice.is_close_to_best else "",
                choice.size / 1e6,
                choice.config.model_dump(exclude_defaults=True),
            )
        # A lead that chance can explain often turns around on other text.
        if report.baseline.is_close_to_best:
            _LOGGER.info("Keeping the given settings: no others are clearly better")
            return report.baseline.config
        _LOGGER.info("Taking choice 1: it is clearly better than the given settings")
        return report.choices[0].config

    def evaluate(self, model_path: Path) -> casewise.EvaluationReport:
        """Measure the quality of a model on the test text.

        Args:
            model_path: Directory of the model.

        Returns:
            The scores of the model.
        """
        model = casewise.Truecaser.load(model_path)
        with self._open_test_text() as lines:
            report = casewise.evaluate(model, lines)
        _LOGGER.info(
            "%s: accuracy %.2f%% on the test text (all lower case: %.2f%%)",
            model_path.name,
            100 * report.accuracy,
            100 * report.lowercase_accuracy,
        )
        return report

    def show_examples(self, model_path: Path) -> None:
        """Restore a few lower-cased sentences of the test text.

        Args:
            model_path: Directory of the model.
        """
        model = casewise.Truecaser.load(model_path)
        with self._open_test_text() as lines:
            originals = [line.rstrip("\n") for line in itertools.islice(lines, _EXAMPLE_COUNT)]
        restored_lines = model.truecase_lines(line.lower() for line in originals)
        for original, restored in zip(originals, restored_lines, strict=True):
            _LOGGER.info("Original: %s", original)
            _LOGGER.info("Restored: %s", restored)

    def _open_test_text(self) -> TextIO:
        path = self.data_path / "test.txt.gz"
        return gzip.open(path, "rt", encoding="utf-8")


def main() -> None:
    """Read the arguments, set up logging and run all steps."""
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("raw", nargs="+", type=Path, help="files with the raw text")
    parser.add_argument("--output", type=Path, required=True, help="directory to create")
    options = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    Runner(options.raw, options.output, casewise.load_settings()).run()


# Training starts worker processes, and each of them reads this file again.
if __name__ == "__main__":
    main()
