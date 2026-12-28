# Changelog

All notable changes to this project are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before version 1.0.0, a minor version may change the Python API, the command line or the model format.

## [0.2.2] - 2026-12-28

### Fixed

- Fix docstrings to comply with linters.

## [0.2.1] - 2026-12-28

### Changed

- The command line reads a logging configuration only if you name it with `--logging-config`.

### Fixed

- `casewise train --overwrite` no longer replaces a directory that only contains a file named `metadata.json`.
- Training no longer deletes files that another program saves at the model path while the model is being written.
- Training no longer fails if the first file, or the first block of a file, has no words to learn from.
- `casewise apply` now writes each batch of lines as soon as it is finished, not only when its buffer is full or the input ends.
- Lines such as `LEI Nº 5 DE MAIO`, `DIE STRAßE IST LANG` and `RIALTAS NA hÉIREANN` now count as lines in capitals. Before, models learned wrong capitals from them.

## [0.2.0] - 2026-12-25

### Added

- The file `metadata.json` of a model now records the version of casewise, the training date and the size of the corpus and the vocabulary.

### Changed

- The model format has a new version. Existing models still work, but casewise 0.1.0 cannot load new ones.
- `casewise prepare` writes `.txt.gz` instead of `.txt.zst` files.

### Removed

- Support for `.zst` files, and with it the dependency `backports-zstd`. Convert existing files, for example with `zstd -dc train.txt.zst | gzip > train.txt.gz`.

## [0.1.0] - 2026-12-25

### Added

- `casewise prepare` cleans raw text, removes duplicates and divides it into files for training, validation and testing.
- `casewise train` trains a truecasing model from correctly cased text, including text that does not fit in memory. The model learns the context of frequent words and remembers the casing of rare ones.
- `casewise optimise` compares combinations of training settings and shows the most accurate models for their size.
- `casewise evaluate` measures the accuracy of a model.
- `casewise apply` restores the casing of text.
- A typed Python API for the same tasks.
- Support for Python 3.11 to 3.15.

[Unreleased]: https://github.com/dmar1n/casewise/compare/0.1.0...main
[0.1.0]: https://github.com/dmar1n/casewise/releases/tag/0.1.0
