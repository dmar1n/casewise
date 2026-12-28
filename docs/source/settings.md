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

## Recommended values

The tables show the default of each setting. The defaults are a good start, so keep them unless a table recommends another value for your case. To find out what works best for your text, use [casewise optimise](usage.md#find-the-best-settings).

### Preparation

The section `preparation` decides how `casewise prepare` divides a raw text. The two shares must add up to less than 1, and the remaining sentences are for training. In Python, use {py:obj}`casewise.PreparationConfig`.

| Setting | Default and recommendation | What it does |
|---|---|---|
| `validation_share` | `0.05` | Share of the sentences for comparing models, here 5%. They go to `validation.txt.gz`. With `0`, this file is left out |
| `test_share` | `0.05` | Share of the sentences for the final evaluation. They go to `test.txt.gz`. With `0`, this file is left out |

### Training

The section `training` decides what a model learns. These settings are saved with the model. [Usage](usage.md#train-a-model) says more about the ones you are most likely to change. In Python, use {py:obj}`casewise.TrainingConfig`.

| Setting | Default and recommendation | What it does |
|---|---|---|
| `order` | `3`<br>For a very small model: `1` | How many words in a row the model looks at: 1, 2 or 3. With `1`, it ignores the neighbouring words and cannot tell *New York* from *new information* |
| `smoothing` | `"interpolation"` | How the model combines single words, pairs and groups of three. `"interpolation"` gives each length a fixed weight. `"kneser-ney"` decides separately for each context, which makes the model larger (best for German). Has no effect if `order` is 1 |
| `min_word_count` | `4`<br>For very small texts: `1` | How often a word must occur for the model to learn its context. Of rarer words, it only remembers the casing. Lower values make the model larger |
| `min_ngram_count` | `1`<br>For a smaller model: `2` | How often a pair or group of three words must occur to be kept. With `2`, models became 44% to 65% smaller in our tests and lost at most 0.1 percentage points of accuracy. Has no effect if `order` is 1 |
| `max_vocabulary_size` | `2097146` | Most forms of words to keep, starting with the most frequent. `new` and `New` are two forms. The default is also the highest possible value |
| `max_candidates` | `4` | Most casings to consider for one word, starting with the most frequent. For example, `us`, `US` and `Us` are three casings |
| `min_candidate_share` | `0.001` | Casings that make up a smaller share of a word's uses are treated as errors and ignored. The default is 0.1%. With `0`, no casing is too rare |
| `min_pattern_words` | `10` | How many different capitalised words must start with the same letters before the model learns an unusual way to capitalise them, such as `IJ` in Dutch *IJsland*. The model uses these patterns for words it does not know and at the start of a sentence |
| `min_pattern_share` | `0.6` | Share of those words that must follow the pattern. Must be more than 0.5 and at most 1. Higher values are stricter |
| `max_pattern_prefix` | `3` | How many letters at the start of a word a pattern can depend on. `IJ` needs 2 |
| `uniform_weight` | `0.001` | Small part of the probability that is spread evenly over all words, so that a casing the model has not seen in a context is unlikely but not impossible. Must be between 0 and 1, both excluded |

### Optimisation

The section `optimisation` lists the values that [casewise optimise](usage.md#find-the-best-settings) tries for each training setting. It tries every combination, so each additional value multiplies the running time. With an empty list, `[]`, the setting keeps its value from the section `training`. In Python, use {py:obj}`casewise.SearchSpace`.

| Setting | Default and recommendation | What it does |
|---|---|---|
| `order` | `[1, 2, 3]` | Values to try for `order` |
| `smoothing` | `["interpolation", "kneser-ney"]` | Methods to try for `smoothing` |
| `min_word_count` | `[1, 2, 4, 7]` | Values to try for `min_word_count`. The text is counted again for each of them, which takes extra time |
| `min_ngram_count` | `[1, 2, 3]` | Values to try for `min_ngram_count` |
| `min_candidate_share` | `[0.0, 0.001, 0.01]` | Values to try for `min_candidate_share` |

Settings not indicated here made no difference in our tests on several corpora.

### Resources

The section `resources` controls how much of your computer casewise uses to prepare, train and optimise. It never changes the model. See [Large corpora](usage.md#large-corpora). In Python, use {py:obj}`casewise.ResourceLimits`.

| Setting | Default and recommendation | What it does |
|---|---|---|
| `workers` | `null`<br>If memory runs out: a lower number, such as `4` | Number of processes that work at the same time. `null` starts one for each available processor. Each process needs memory of its own |
| `memory_limit` | `"12GB"`<br>With less free memory: a lower value, such as `"6GB"` | Memory for adding up the counts and removing duplicates before the disk is used. The processes need memory in addition |
| `work_dir` | `null`<br>For large corpora: a directory on a fast disk with enough space | Existing directory for temporary files, which are deleted at the end. `null` uses the temporary directory of your system. In our [benchmarks](https://github.com/dmar1n/casewise/blob/main/benchmarks/README.md#training-on-large-texts), 10 GB of text needed 64 GB |
| `block_size` | `16777216` | Size in bytes of the pieces of text that are given to the processes. The default is 16 MiB. Larger pieces need more memory |
| `queued_blocks_per_worker` | `2` | How many pieces of text are read ahead for each process, so that it does not have to wait. Higher values need more memory |

### Inference

The section `inference` is about using a model on the command line. In Python, pass these values to {py:obj}`Truecaser.truecase_lines <casewise.Truecaser.truecase_lines>` instead.

| Setting | Default and recommendation | What it does |
|---|---|---|
| `capitalize_first` | `false`<br>For text that people will read: `true` | Whether `casewise apply` starts every line with a capital. With `false`, the first word is written as it would be in the middle of a sentence |
| `lines_per_batch` | `256` | How many lines `casewise apply` and `casewise evaluate` process together. Higher values are faster, but the output comes later |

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

While it trains, the command line reports each step. To control these messages, name a file with `--logging-config` before the command, for example `casewise --logging-config config/logging.json train ...`. The file has the format of Python's [dictConfig](https://docs.python.org/3/library/logging.config.html#logging-config-dictschema), which can run code, so only use files you trust. Without the option, casewise reads no such file.

To see only warnings, set the level of `root` to `WARNING`:

```json
"root": {
  "level": "WARNING",
  "handlers": ["console"]
}
```

Keep `"disable_existing_loggers": false`. Otherwise Python turns off the messages of casewise itself.

casewise never changes the logging setup. Its messages go to the logger named `casewise`.
