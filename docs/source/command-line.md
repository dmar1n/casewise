# Command line

```console
$ casewise [OPTIONS] COMMAND [ARGS]...
```

Add `--help` or `-h` to any command to see its options.

| Exit status | Meaning |
|---|---|
| 0 | Success |
| 1 | Something went wrong while the command ran, or you stopped it with {kbd}`Ctrl+C` |
| 2 | The command was not understood: an option is unknown, missing or out of range, or an input file does not exist |

Error messages go to standard error, so they never mix with the restored text.

These options go before the command:

| Option | Meaning |
|---|---|
| `--config FILE` | Settings file. The default is `config/config.json`, if it exists. See [Settings](settings.md) |
| `--logging-config FILE` | Logging configuration. The default is `config/logging.json`, if it exists |
| `--version` | Show the installed version and stop. No command is needed |

## casewise prepare

Clean raw text and divide it for training and evaluation. See [Prepare the text](usage.md#prepare-the-text).

```console
$ casewise prepare raw.txt --output data
```

| Argument | Meaning |
|---|---|
| `RAW...` | One or more UTF-8 files with one sentence per line: plain text, `.gz` or `.zst` |
| `--output DIRECTORY` | Directory to create for `train.txt.zst`, `validation.txt.zst` and `test.txt.zst`. It must not exist yet. Required |

These options replace values from the settings file:

| Option | Meaning |
|---|---|
| `--validation-share SHARE` | Share of the sentences for comparing models. The default is 0.05; 0 leaves the file out |
| `--test-share SHARE` | Share of the sentences for the final evaluation. The default is 0.05; 0 leaves the file out |
| `--workers N`, `--memory-limit SIZE`, `--work-dir DIRECTORY` | The same as for [casewise train](#casewise-train) |

## casewise train

Train a model from correctly cased text. See [Train a model](usage.md#train-a-model).

```console
$ casewise train corpus.txt --model english.model
```

| Argument | Meaning |
|---|---|
| `CORPUS...` | One or more UTF-8 files with one sentence per line: plain text, `.gz` or `.zst` |
| `--model DIRECTORY` | Where to save the model. Required |
| `--overwrite` | Replace an existing model |

These options replace values from the settings file:

| Option | Meaning |
|---|---|
| `--order N` | How many words in a row to count: 1, 2 or 3 |
| `--min-word-count N` | Remember only the casing of rarer words, not their context |
| `--min-ngram-count N` | Leave out rarer pairs and groups of three words |
| `--workers N` | Number of counting processes, at least 1. By default, one for each available processor |
| `--memory-limit SIZE` | Memory for adding up counts before the disk is used, such as `6GB` |
| `--work-dir DIRECTORY` | Existing directory for large temporary files. By default, the temporary directory of your system |

## casewise optimise

Compare training settings and show the best ones. See [Find the best settings](usage.md#find-the-best-settings).

```console
$ casewise optimise data/train.txt.zst --validation data/validation.txt.zst --output results
```

| Argument | Meaning |
|---|---|
| `CORPUS...` | One or more files for training, in the same formats as for `train` |
| `--validation FILE` | Text for comparing the models, in the same formats. Repeat the option for several files. Required |
| `--output DIRECTORY` | Directory to create for the results. It must not exist yet. Required |
| `--workers N`, `--memory-limit SIZE`, `--work-dir DIRECTORY` | The same as for [casewise train](#casewise-train) |

The values to try are in the section `optimisation` of the settings file.

## casewise apply

Restore the casing of standard input, line by line. See [Restore text](usage.md#restore-text).

```console
$ casewise apply --model english.model < input.txt > output.txt
```

| Option | Meaning |
|---|---|
| `--model DIRECTORY` | Model to use. Required |
| `--capitalize-first`, `--no-capitalize-first` | Start every line with a capital, or do not. Replaces the value from the settings file |

## casewise evaluate

Measure accuracy on correctly cased text. See [Measure the quality](usage.md#measure-the-quality).

```console
$ casewise evaluate held-out.txt --model english.model
```

| Argument | Meaning |
|---|---|
| `REFERENCE...` | One or more files in the same formats as for training. Use text that was not part of the training corpus |
| `--model DIRECTORY` | Model to evaluate. Required |

## Shell completion

Your shell can complete commands, options and file names when you press {kbd}`Tab`. If casewise is installed in a virtual environment, activate that first. Then turn on completion for the current session.

Bash 4.4 or newer:

```bash
eval "$(_CASEWISE_COMPLETE=bash_source casewise)"
```

Zsh:

```zsh
eval "$(_CASEWISE_COMPLETE=zsh_source casewise)"
```

Fish:

```fish
_CASEWISE_COMPLETE=fish_source casewise | source
```

To keep completion on, see [Shell Completion](https://click.palletsprojects.com/en/stable/shell-completion/) in the documentation of Click, the library behind the command line.
