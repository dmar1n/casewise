# Getting started

In a few minutes, you train a very small model and use it to repair some text.

## Install

You need Python 3.11 or newer. The `train` extra installs DuckDB, which is needed to prepare text and to train:

```console
$ pip install "casewise[train]"
```

If you only want to use models that are already trained, leave out the extra. The installation is then about half the size:

```console
$ pip install casewise
```

## Train a model

A model learns from text with correct casing and one sentence per line. Download {download}`corpus.txt <examples/corpus.txt>` or save these lines under that name:

```{literalinclude} examples/corpus.txt
:language: text
```

```console
$ casewise train corpus.txt --model example.model --min-word-count 1
```

This creates a directory named `example.model`, with all the necessary files to run the model on new text.

By default, the model learns the context only of words that occur at least four times. That is sensible for a large corpus but not for 16 sentences, so `--min-word-count 1` includes every word.

## Restore some text

```console
$ echo "WE LIVE IN NEW YORK" | casewise apply --model example.model
we live in New York
$ echo "we need new information" | casewise apply --model example.model
we need new information
```

The first word stays in lower case, which is useful when another program reads the result. For human readers, ask for a capital at the start of each line:

```console
$ echo "my iphone is in berlin" | casewise apply --model example.model --capitalize-first
My iPhone is in Berlin
```

## The same in Python

Save this as `example.py` next to `corpus.txt`, and run it with `python example.py`:

```{testcode}
from pathlib import Path

import casewise

if __name__ == "__main__":
    corpus = Path("corpus.txt")
    model_dir = Path("python-example.model")
    config = casewise.TrainingConfig(min_word_count=1)

    casewise.train([corpus], model_dir, config)
    model = casewise.Truecaser.load(model_dir)
    print(model.truecase("WE LIVE IN NEW YORK"))
```

Output:

```{testoutput}
we live in New York
```

```{important}
Keep the line `if __name__ == "__main__":` in scripts that prepare text, train or optimise. These functions start several processes, and each of them reads your script again.
```

This model knows only 45 words. [Usage](usage.md) shows how to train a real one.
