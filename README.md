# casewise

[![PyPI - Version](https://img.shields.io/pypi/v/casewise)](https://pypi.org/project/casewise/)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/casewise)](https://pypi.org/project/casewise/)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/casewise)](https://pypi.org/project/casewise/)
[![License](https://img.shields.io/github/license/dmar1n/casewise)](https://github.com/dmar1n/casewise/blob/main/LICENSE)
[![CI](https://github.com/dmar1n/casewise/actions/workflows/ci.yml/badge.svg)](https://github.com/dmar1n/casewise/actions/workflows/ci.yml)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://pre-commit.com/)

casewise restores the correct casing of text. You train a model on your own text, in any language that separates words and has upper and lower case.

```text
WE LIVE IN NEW YORK      →  we live in New York
we need new information  →  we need new information
```

- **Uses context.** The model knows that *new* has a capital before *York*, but not before *information*.
- **Has no language rules.** It learns even special cases such as Dutch *IJsland* and Irish *hÉireann* from the text.
- **Runs on a normal computer.** Training needs no GPU and works on text that does not fit in memory.
- **Keeps your text intact.** Only the casing changes, never letters, punctuation or spaces.
- **Is safe to share.** Loading a model never runs code from it.

## Install

You need Python 3.11 or newer. casewise is tested on Linux.

```console
pip install "casewise[train]"
```

If you only use models that are already trained, `pip install casewise` is enough.

## Use

You need correctly cased UTF-8 text with one sentence per line, as plain text, `.gz` or `.zst`.

```console
casewise prepare raw.txt --output data
casewise train data/train.txt.zst --model english.model
casewise evaluate data/test.txt.zst --model english.model
echo "she moved to new york" | casewise apply --model english.model
```

The same in Python:

```python
from pathlib import Path

import casewise

if __name__ == "__main__":  # Training starts several processes.
    casewise.prepare([Path("raw.txt")], Path("data"))
    casewise.train([Path("data/train.txt.zst")], Path("english.model"))

    model = casewise.Truecaser.load(Path("english.model"))
    print(model.truecase("she moved to new york", capitalize_first=True))
```

The [documentation](https://dmar1n.github.io/casewise/) explains every step, all settings and how to find the best ones for your text.

## Benchmarks

Share of words with the right casing, on public sentences from [Tatoeba](https://tatoeba.org/en/downloads) that were not used for training. These are the five languages with the most text:

| Language | All lower case | [sacremoses](https://github.com/hplt-project/sacremoses) | casewise | Errors compared with sacremoses |
|---|---|---|---|---|
| English | 94.25% | 99.49% | **99.71%** | 44% fewer |
| Italian | 95.83% | 99.72% | **99.84%** | 44% fewer |
| German | 78.56% | 96.89% | **99.00%** | 68% fewer |
| French | 98.10% | 99.58% | **99.70%** | 28% fewer |
| Portuguese | 96.39% | 99.13% | **99.41%** | 32% fewer |

- **Accuracy:** casewise made fewer errors than sacremoses in 17 of 19 languages, both with default settings and with those that `casewise optimise` chose on separate text. The table shows the latter. In the other two, Bulgarian and Polish, chance could explain the difference.
- **Speed:** casewise learned 1.7 million English sentences in 16 seconds on 12 processor threads and restores 121,000 words per second on one core. sacremoses needed 30 seconds and restores 76,000.
- **Size:** because it stores context, the English model takes 31 to 42 MB instead of 1.4 MB.
- **Large texts:** training on 10 GB of text took 27 minutes and 13.5 GB of memory.

Tatoeba sentences are short and simple, so expect lower accuracy for news or web text. The [benchmark page](https://github.com/dmar1n/casewise/blob/main/benchmarks/README.md) has all languages, a comparison with Stanford CoreNLP, and the commands to repeat everything.

## Limits

- Turkish and Azeri are not supported, because they pair `I` with `ı` and `İ` with `i`.
- Accents are not restored: Greek `ΑΘΗΝΑ` cannot become `Αθήνα`.
- There are no ready-trained models to download.

## Contribute

See [CONTRIBUTING.md](https://github.com/dmar1n/casewise/blob/main/CONTRIBUTING.md) for how to set up, test and release the project, and [CHANGELOG.md](https://github.com/dmar1n/casewise/blob/main/CHANGELOG.md) for what has changed. Please report security problems [privately](https://github.com/dmar1n/casewise/security/policy).

## License

[MIT](https://github.com/dmar1n/casewise/blob/main/LICENSE)
