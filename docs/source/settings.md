# Settings

```{testsetup}
from pathlib import Path

Path("my-settings.json").write_text('{"training": {"order": 2}}')
```

You can use casewise without changing any setting. If you do want to change some, put them in a file so that you do not have to repeat them.

## The settings file

The command line reads `config/config.json` from the current directory if that file exists. To use another file, name it *before* the command:

```console
$ casewise --config my-settings.json train corpus.txt --model english.model
```

A file only needs the settings you want to change:

```json
{
  "training": {
    "min_ngram_count": 2
  },
  "resources": {
    "workers": 4,
    "work_dir": "/fast-disk/tmp"
  }
}
```

A misspelled name or an impossible value stops the program with an error message.

These are all settings with their defaults:

```{doctest}
>>> import casewise
>>> print(casewise.Settings().model_dump_json(indent=2))
{
  "preparation": {
    "validation_share": 0.05,
    "test_share": 0.05
  },
  "training": {
    "order": 3,
    "smoothing": "interpolation",
    "min_word_count": 4,
    "min_ngram_count": 1,
    "max_vocabulary_size": 2097146,
    "max_candidates": 4,
    "min_candidate_share": 0.001,
    "min_pattern_words": 10,
    "min_pattern_share": 0.6,
    "max_pattern_prefix": 3,
    "uniform_weight": 0.001
  },
  "optimisation": {
    "order": [
      1,
      2,
      3
    ],
    "smoothing": [
      "interpolation",
      "kneser-ney"
    ],
    "min_word_count": [
      1,
      2,
      4,
      7
    ],
    "min_ngram_count": [
      1,
      2,
      3
    ],
    "max_vocabulary_size": [],
    "max_candidates": [],
    "min_candidate_share": [
      0.0,
      0.001,
      0.01
    ],
    "min_pattern_words": [],
    "min_pattern_share": [],
    "max_pattern_prefix": [],
    "uniform_weight": []
  },
  "resources": {
    "workers": null,
    "memory_limit": "12GB",
    "work_dir": null,
    "block_size": 16777216,
    "queued_blocks_per_worker": 2
  },
  "inference": {
    "capitalize_first": false,
    "lines_per_batch": 256
  }
}
```

- `preparation` is about dividing a raw text into files. See {py:obj}`casewise.PreparationConfig`.
- `training` affects the model and is saved with it. See {py:obj}`casewise.TrainingConfig`.
- `optimisation` lists the values that `casewise optimise` tries. See [Finding the best settings](usage.md#find-the-best-settings).
- `resources` controls how much of your computer preparing, training and optimising use. It does not affect the model. See {py:obj}`casewise.ResourceLimits`.
- `inference` is about using a model. See {py:obj}`casewise.InferenceConfig`.

[Usage](usage.md#train-a-model) explains the settings you are most likely to change.

## Other ways to change a setting

If a setting is given in several places, the first of these wins:

1. A command-line option, such as `--order 1`. Only the most common settings have one.
2. An environment variable. Its name is `CASEWISE_`, the section, two underscores and the setting:

   ```console
   $ CASEWISE_TRAINING__ORDER=1 casewise train corpus.txt --model english.model
   ```

3. The settings file.
4. The default.

## Settings in Python

Python functions do not read the settings file by themselves. Load it and pass on what you need:

```{doctest}
>>> from pathlib import Path
>>> settings = casewise.load_settings(Path("my-settings.json"))
>>> settings.training.order
2
```

```python
casewise.train(corpus_paths, model_path, settings.training, limits=settings.resources)
```

## Messages and logging

While it trains, the command line reports each step. `config/logging.json` controls these messages, in the format of Python's [dictConfig](https://docs.python.org/3/library/logging.config.html#logging-config-dictschema). It is found in the same way as the settings file. To use another one, add `--logging-config` before the command.

To see only warnings, set the level of `root` to `WARNING`:

```json
"root": {
  "level": "WARNING",
  "handlers": ["console"]
}
```

```{warning}
Only use logging files that you trust. This format can run Python code.
```

Keep `"disable_existing_loggers": false`. Otherwise Python turns off the messages of casewise itself.

In your own Python programs, casewise never changes the logging setup. Its messages go to the logger named `casewise`.
