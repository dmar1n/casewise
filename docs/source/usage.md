# Usage

A model for real use takes five steps:

1. [Prepare the text](#prepare-the-text)
2. [Train a model](#train-a-model)
3. [Find the best settings](#find-the-best-settings) (optional)
4. [Measure the quality](#measure-the-quality)
5. [Restore text](#restore-text)

Tip: [scripts/run_pipeline.py](https://github.com/dmar1n/casewise/blob/main/scripts/run_pipeline.py) runs all of them from Python.

## Prepare the text

You need correctly cased text in one language, with one sentence per line. It must be UTF-8, as plain text or as `.gz` files. Use text like the text you want to repair, and as much as you can get. There is no need to separate punctuation from words or to change the first word of a sentence.

```console
$ casewise prepare raw.txt --output data
```

This removes duplicates and lines without usable casing, shuffles the sentences and divides them:

| File | Share | Purpose |
|---|---|---|
| `data/train.txt.gz` | 90% | Training |
| `data/validation.txt.gz` | 5% | Comparing settings |
| `data/test.txt.gz` | 5% | The final evaluation |

Two problems need your own judgement, because casewise cannot recognise them reliably:

- **Headlines In Title Case** teach the model that ordinary words are names. Leave them out if you can.
- **Placeholders** such as `NAME` or `DATE` teach it that these words are written in capitals.

```{testcode}
from pathlib import Path

import casewise

if __name__ == "__main__":
    report = casewise.prepare([Path("corpus.txt")], Path("data"))
    print(report.training, report.validation, report.test)
```

```{testoutput}
14 1 1
```

## Train a model

```console
$ casewise train data/train.txt.gz --model english.model
```

```{testcode}
from pathlib import Path

import casewise

if __name__ == "__main__":
    casewise.train(
        [Path("corpus.txt")],
        Path("english.model"),
        casewise.TrainingConfig(min_word_count=1),
        limits=casewise.ResourceLimits(workers=2),
    )
```

The defaults are a good start. These options are worth knowing:

- `--min-ngram-count 2` leaves out groups of words that occur only once. Models became 44% to 65% smaller in our tests and lost at most 0.1 percentage points of accuracy.
- `--min-word-count` is the number of times a word must occur for the model to learn its context. Of rarer words, it only remembers the casing. The default is 4. Lower values gave larger models and slightly more errors in our tests. Use 1 for very small texts.
- `--order 1` ignores the neighbouring words. The model is much smaller, but cannot tell *New York* from *new information*.

A model is a directory. To share it, copy the whole directory. Loading a model never runs code from it.

The file `metadata.json` in the output directory includes settings and information about the model. Under `statistics`, it also shows how much text the model has seen:

| Entry | Meaning |
| --- | --- |
| `lines` | Lines of the corpus that are not blank |
| `words` | Words of the corpus, without numbers and punctuation |
| `learned_words` | Words whose casing was useful for training. The others are capitals at the start of a sentence and lines entirely in upper case |
| `vocabulary_size` | Forms of words whose context the model knows |
| `rare_words` | Forms of words of which the model only remembers the casing |

```{warning}
A model contains words and short phrases from its corpus, including words that occur only once. Some of them are stored as readable text. Do not publish a model that was trained on confidential text or has personal data.
```

### Large corpora

Training works on text that does not fit in memory by using temporary files. Put them on a fast disk with enough space, and use fewer processes if memory runs out:

```console
$ casewise train corpus.txt.gz --model english.model --work-dir /fast-disk/tmp --workers 4 --memory-limit 6GB
```

`--memory-limit` applies to the step that adds up the counts. The counting processes need memory in addition. None of these options changes the model. See the [benchmarks](https://github.com/dmar1n/casewise/blob/main/benchmarks/README.md) for the time and space to expect.

## Find the best settings

The best settings depend on your text. `optimise` tries different combinations and shows the most accurate models for their size:

```console
$ casewise optimise data/train.txt.gz --validation data/validation.txt.gz --output results
```

A star in the table means that the difference from the most accurate model could be chance:

- If the last row, `now`, has a star, your current settings are as accurate as any others that were tried. Keep them, unless you want a smaller model.
- For a smaller model, go down the table and stop before the first one without a star.

Then train the model you chose with its settings file:

```console
$ casewise --config results/2.json train data/train.txt.gz --model final.model
```

`results/all.csv` lists all models that were tried. To try other values, change the search space under the section `optimisation` in your [settings](settings.md). In Python, use {py:obj}`casewise.optimise`.

## Measure the quality

Use text that was not part of the training text. This example uses the model from [Getting started](getting-started.md) and {download}`held-out.txt <examples/held-out.txt>`:

```console
$ casewise evaluate held-out.txt --model example.model
Words compared        22
Accuracy              95.45%
All lower case        63.64%
Unknown words         75.00% of 4

Class   Precision  Recall      F1    Words
lower      93.33% 100.00%  96.55%       14
title     100.00%  80.00%  88.89%        5
upper     100.00% 100.00% 100.00%        2
mixed     100.00% 100.00% 100.00%        1
```

casewise changes the text to lower case, restores it and compares the result with the original. Numbers, punctuation and capitals that are only due to the start of a sentence do not count.

*All lower case* is the accuracy of doing nothing. Compare with this number: most words are in lower case anyway, so 95% can be a poor result. The table shows each kind of word separately: `house`, `House`, `NASA` and `iPhone`.

```{testsetup}
from pathlib import Path

import casewise

casewise.train(
    [Path("corpus.txt")],
    Path("example.model"),
    casewise.TrainingConfig(min_word_count=1),
)
Path("input.txt").write_text("WE LIVE IN NEW YORK\nthe eu needs new cars\n")
```

```{doctest}
>>> from pathlib import Path
>>> import casewise
>>> model = casewise.Truecaser.load(Path("example.model"))
>>> with Path("held-out.txt").open(encoding="utf-8") as lines:
...     report = casewise.evaluate(model, lines)
>>> f"{report.accuracy:.2%}"
'95.45%'
```

`casewise.evaluate` takes lines of text. To read a `.gz` file, use `gzip.open(path, "rt", encoding="utf-8")`.

## Restore text

`apply` reads lines from standard input and writes them to standard output:

```console
$ casewise apply --model example.model < input.txt > output.txt
```

In Python, load the model once and use it as often as you like. For many lines, `truecase_lines` is faster than separate calls and reads its input as needed:

```{doctest}
>>> model.truecase("she met angela merkel at nasa")
'she met Angela Merkel at NASA'
>>> with Path("input.txt").open(encoding="utf-8") as lines:
...     print("".join(model.truecase_lines(lines)), end="")
we live in New York
the EU needs new cars
```

**The first word** is written as it would be in the middle of a sentence. For text that people will read, ask for a capital, or use `--capitalize-first` on the command line:

```{doctest}
>>> model.truecase("my iphone is new", capitalize_first=True)
'My iPhone is new'
```

**Words the model knows** get their casing from the model, whatever the input looks like. **Unknown words**, and words that occur less often in the training text than `--min-word-count`, keep a casing that seems intentional, unless the whole line is in capitals:

```{doctest}
>>> model.truecase("he met McKinsey in BERLIN")
'he met McKinsey in Berlin'
>>> model.is_known("McKinsey")
False
```

## Retrain on new data

When you have new text, you can train on it with the settings that an earlier [search](#find-the-best-settings) found, without searching again. Training always starts from the beginning: a model cannot be extended.

1. Prepare the old and the new raw text together. This removes sentences that occur in both and keeps the new test sentences out of the training text:

   ```console
   $ casewise prepare raw.txt new.txt --output new-data
   ```

2. Train with the settings file you chose from the earlier results, here `results/2.json`:

   ```console
   $ casewise --config results/2.json train new-data/train.txt.gz --model new.model
   ```

3. Compare the old and the new model on the same test text:

   ```console
   $ casewise evaluate new-data/test.txt.gz --model final.model
   $ casewise evaluate new-data/test.txt.gz --model new.model
   ```

In Python, load the settings file and pass on its values:

```python
from pathlib import Path

import casewise

if __name__ == "__main__":
    settings = casewise.load_settings(Path("results/2.json"))
    casewise.train(
        [Path("new-data/train.txt.gz")],
        Path("new.model"),
        settings.training,
        limits=settings.resources,
    )
```

Some things to know about the settings file:

- **It replaces `config/config.json`**, which is not read when you use `--config`. To use the settings for every training, copy the section `training` from `results/2.json` to `config/config.json`.
- **It also contains the `resources` of the search.** On another computer, you may have to change them, for example with `--workers` and `--memory-limit`.
- **If you no longer have it**, open `metadata.json` in the directory of the old model. Copy the values under `config` to the section `training` of a settings file.

Search again if the new text is of another kind or much larger than the old one, because the best settings may then be different. First copy the section `training` to `config/config.json` as described above, so that the search also uses your own `optimisation` and compares everything with the old settings:

```console
$ casewise optimise new-data/train.txt.gz --validation new-data/validation.txt.gz --output new-results
```

The old settings are then in the row `now`. If it has a star, you can keep them.

## Use your own tokenizer

The built-in tokenizer splits a line at spaces, punctuation, apostrophes and hyphens. That works for all languages that put spaces between words. For anything else, pass an object with two members to {py:obj}`casewise.train`:

- `name` identifies the tokenizer and is saved with the model.
- `find_spans(text)` returns the start and end of each token, from left to right and without overlaps.

This one keeps words such as *didn't* in one piece. Put the class in a file of its own, because every training process must be able to import it:

```{literalinclude} examples/apostrophe_tokenizer.py
:language: python
```

Pass it for training and for loading. Loading fails if the tokenizer does not match:

```{testcode}
from pathlib import Path

import apostrophe_tokenizer
import casewise

if __name__ == "__main__":
    tokenizer = apostrophe_tokenizer.ApostropheTokenizer()
    casewise.train(
        [Path("corpus.txt")],
        Path("apostrophe.model"),
        casewise.TrainingConfig(min_word_count=1),
        tokenizer=tokenizer,
    )
    model = casewise.Truecaser.load(Path("apostrophe.model"), tokenizer)
    print(model.truecase("he didn't live in new york"))
```

```{testoutput}
he didn't live in New York
```

The command line always uses the built-in tokenizer.
