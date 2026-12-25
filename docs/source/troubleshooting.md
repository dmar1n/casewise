# Limits and troubleshooting

## What casewise cannot do

**Turkish and Azeri** are not supported. They pair `I` with `ı` and `İ` with `i`, which needs its own rules.

**Languages without spaces between words**, such as Thai, need [your own tokenizer](usage.md#use-your-own-tokenizer). Languages without upper and lower case do not need a truecaser.

**Accents are not restored.** Greek drops its accents in capitals. Since only casing changes, `ΑΘΗΝΑ` cannot become `Αθήνα`. Lower-case Greek with its accents works.

**Sentences are not split.** Give the model one sentence per line.

**No trained models are included.** You need to train your own.

## Unexpected results

**A name stays in lower case.** The model probably does not know it. Check with {py:obj}`Truecaser.is_known <casewise.Truecaser.is_known>`. Add text that contains the name in the middle of a sentence and train again. Once can be enough, but the model learns the context of a name only from several examples.

**A common word is written with a capital or in capitals.** Look for headlines and placeholders in the corpus. See [Prepare the text](usage.md#prepare-the-text).

**A word in capitals is not changed.** A word that is unknown, or was too rare in training, keeps its casing unless the whole line is in capitals. If you know that the casing of your input means nothing, change it to lower case first:

```python
model.truecase(line.lower())
```

**The first word has no capital.** This is the default. Use `--capitalize-first` or `capitalize_first=True`.

## Error messages

- `english.model already exists`: Choose another name, or add `--overwrite` to replace the model.
- `english.model is not a model, so it will not be replaced`: The path holds something else. `--overwrite` only replaces models, to protect your files.
- `data already exists` or `results already exists`: `casewise prepare` and `casewise optimise` never change an existing directory. Choose another name for `--output`.
- `The text has too few usable sentences to divide`: The raw text is very small, or most lines are empty, without letters or in capitals. Use more text, or set `--validation-share 0`.
- `Preparing and training need DuckDB, which is not installed`: Install casewise with its `train` extra. See [Getting started](getting-started.md#install).
- `The corpus has no words that occur often enough to learn from`: The corpus is empty or very small, or all of it is in capitals. For a small corpus, try `--min-word-count 1`.
- `The corpus is not valid UTF-8 near ...`: The file uses another encoding. If you know which one, convert it, for example with `iconv -f ISO-8859-1 -t UTF-8 old.txt > corpus.txt`.
- `Cannot read ...: .zst files are not supported`: casewise 0.1.0 could read and write these files. Convert them, for example with `zstd -dc train.txt.zst | gzip > train.txt.gz`.
- `File ... does not exist` or `Directory ... does not exist`: Check the path. It is relative to the directory you run the command in.
- `Cannot load a model from ...`: The directory is not a model, or the model is incomplete. Copy the whole directory, not single files.
- `The model needs the tokenizer ...`: Load the model with the tokenizer it was trained with. See [Use your own tokenizer](usage.md#use-your-own-tokenizer).
- `Invalid settings ...`: The message names the setting and the problem. See [Settings](settings.md).
- `BrokenProcessPool`: In a script, make sure that training is inside `if __name__ == "__main__":`, as in [Getting started](getting-started.md). Otherwise, the computer probably ran out of memory. See [Large corpora](usage.md#large-corpora).
