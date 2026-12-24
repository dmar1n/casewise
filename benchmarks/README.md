# Benchmarks

- [Accuracy](#accuracy) and [speed](#speed) compared with other truecasers
- [Training on large texts](#training-on-large-texts)
- [How to repeat the measurements](#repeat-the-measurements)

## Accuracy

The share of words with the right casing, after the test sentences were changed to lower case and restored. The sentences come from Tatoeba. Of each language, 85% were for training, 5% for choosing settings and 10% for testing.

| Language | Training sentences | Test words | All lower case | sacremoses | casewise, default | casewise, optimised | Errors |
|---|---|---|---|---|---|---|---|
| English | 1,736,854 | 1,437,820 | 94.25% | 99.49% | **99.71%** | **99.71%** | 44% fewer |
| Italian | 847,809 | 504,523 | 95.83% | 99.72% | **99.84%** | **99.84%** | 44% fewer |
| German | 670,553 | 528,233 | 78.56% | 96.89% | 98.98% | **99.00%** | 68% fewer |
| French | 623,572 | 506,130 | 98.10% | 99.58% | **99.70%** | **99.70%** | 28% fewer |
| Portuguese | 379,411 | 298,645 | 96.39% | 99.13% | **99.41%** | **99.41%** | 32% fewer |
| Hungarian | 378,997 | 194,979 | 97.75% | 99.53% | **99.64%** | **99.64%** | 24% fewer |
| Spanish | 377,804 | 277,067 | 97.37% | 99.18% | 99.61% | **99.62%** | 53% fewer |
| Dutch | 171,593 | 110,974 | 96.79% | 99.55% | **99.66%** | **99.66%** | 25% fewer |
| Lithuanian | 136,640 | 59,766 | 97.58% | 99.70% | **99.74%** | **99.74%** | 13% fewer |
| Finnish | 131,744 | 61,104 | 96.60% | 99.34% | **99.45%** | **99.45%** | 17% fewer |
| Polish | 116,577 | 57,857 | 96.91% | 99.31% | **99.32%** | **99.32%** | Not clear |
| Czech | 76,817 | 37,021 | 96.07% | 99.32% | **99.58%** | **99.58%** | 38% fewer |
| Danish | 56,527 | 34,794 | 96.98% | 99.36% | **99.59%** | **99.59%** | 36% fewer |
| Swedish | 48,351 | 26,415 | 97.52% | 99.34% | **99.71%** | **99.71%** | 57% fewer |
| Greek | 36,831 | 20,856 | 94.65% | 99.05% | **99.17%** | **99.17%** | 12% fewer |
| Romanian | 36,164 | 24,700 | 97.52% | 99.44% | **99.53%** | **99.53%** | 17% fewer |
| Slovak | 28,461 | 12,099 | 95.82% | 99.15% | **99.42%** | **99.42%** | 32% fewer |
| Bulgarian | 21,804 | 12,257 | 96.93% | **99.41%** | 99.37% | 99.37% | Not clear |
| Latvian | 17,772 | 8,675 | 97.83% | 99.41% | **99.50%** | **99.50%** | 16% fewer |

- **All lower case** is the accuracy of doing nothing, which any tool must beat.
- **sacremoses** 0.2.0 is the truecaser most used in machine translation. It learns the most frequent casing of each word. It received the same training text, with its own tokenizer and default options.
- **casewise, default** uses the default settings.
- **casewise, optimised** uses the settings that `casewise optimise` found to be the most accurate on the validation text, or the default settings if chance could explain the difference. The test text played no part in this choice.
- **Errors** compares *casewise, optimised* with sacremoses. *Not clear* means that chance could explain the difference (sign test, 5% level). With 19 languages, one false alarm would be no surprise.

What we see:

- With default settings, casewise made fewer errors than sacremoses in 17 languages. For Bulgarian and Polish the difference is not clear. The same is true with optimised settings.
- The default settings are hard to beat. In 15 languages, `optimise` found nothing clearly better on the validation text, so both columns show the same model. Other settings made 1% to 3% fewer errors in English, German and Spanish, but not in Finnish.
- Context helps most where casing depends on it. German writes nouns with a capital, and casewise made 68% fewer errors there.

For English, we also tested the ready-made model of [Stanford CoreNLP](https://stanfordnlp.github.io/CoreNLP/truecase.html) 4.6.0: it reached 95.15%, compared with 99.71% for casewise. The comparison is not quite fair, because that model was trained on other text and cannot be adapted easily. In 6% of the sentences, it wrote at least half of the words with a capital, as in headlines.

[results.csv](results.csv) has all results, including those of casewise without context (`order=1`) and the settings that were chosen.

### What the numbers do not show

- We chose the default `min_word_count`, the values that `optimise` tries and the rule for keeping the default settings after seeing results for these languages, including their test texts. On new text, casewise may do slightly worse than shown here.
- Tatoeba sentences are short, simple and often similar to each other. Expect lower accuracy for news or web text.
- The scores leave out words whose capital is only due to the start of a sentence, for every tool.
- Estonian, Irish, Croatian, Maltese and Slovene are supported, but have fewer than 10,000 sentences on Tatoeba. That is too few to compare tools.

## Speed

English, with 1,736,854 training sentences:

| | Training | Restoring, on one core | Model size |
|---|---|---|---|
| sacremoses | 30 s | 76,000 words/s | 1.4 MB |
| Stanford CoreNLP | Ready-made | 25,000 words/s | 104 MB |
| casewise without context (`order=1`) | 14 s | 132,000 words/s | 0.8 MB |
| casewise, default | 16 s | 121,000 words/s | 31 MB |
| casewise, optimised (Kneser-Ney smoothing) | 16 s | 110,000 words/s | 42 MB |

Loading a program or model is not included. Training used all 12 processor threads. sacremoses could use them only for splitting the text into words. Finding the best settings with `casewise optimise` takes extra time: about 8 minutes for a text of this size.

## Training on large texts

Default settings with `min_ngram_count=2` and a memory limit of 12 GB for DuckDB:

| Text | Time | Peak memory | Temporary files | Model |
|---|---|---|---|---|
| 1 GB | 2.2 minutes | 12.5 GB | 2.2 GB | 0.15 GB |
| 10 GB | 27 minutes | 13.5 GB | 64 GB | 1.3 GB |

The text is generated and repeats itself less than real text, so real text should need less time and disk space. Larger texts have not been tested. The 10 GB were measured with `min_word_count=2`; for 1 GB, this made little difference.

## Repeat the measurements

All results were measured in December 2026 on a computer with 12 processor threads and 31 GB of memory, running Linux. The scripts need a copy of this repository.

**Accuracy and speed.** Download the sentences of one or more languages. Tatoeba publishes a new export every week, so your results will differ slightly from ours, which use the export of 19 December 2026:

```console
curl --create-dirs -O --output-dir benchmarks/output/exports https://downloads.tatoeba.org/exports/per_language/deu/deu_sentences.tsv.bz2
uv run --with sacremoses==0.2.0 python benchmarks/compare_truecasers.py benchmarks/output/exports/*.bz2 --output benchmarks/output
```

Add `--timing` to measure the speed as well. No other program should be busy at the same time.

To include CoreNLP for English, [download it](https://stanfordnlp.github.io/CoreNLP/download.html) and let it restore the test sentences before you run the comparison:

```console
uv run python benchmarks/compare_truecasers.py benchmarks/output/exports/eng_sentences.tsv.bz2 --output benchmarks/output --split-only
realpath benchmarks/output/eng/input.txt > files.txt
java -Xmx8g -cp "stanford-corenlp-4.6.0/*" edu.stanford.nlp.pipeline.StanfordCoreNLP \
    -annotators tokenize,truecase -ssplit.eolonly true -truecase.overwriteText true \
    -outputFormat conll -output.columns idx,word \
    -filelist files.txt -outputDirectory benchmarks/output/eng -threads 1
```

**Training on large texts.** This script works on Linux only:

```console
uv run python benchmarks/measure_training.py --gigabytes 1 --work-dir /fast-disk/tmp
```

The sentences come from [Tatoeba](https://tatoeba.org/en/downloads) and are available under the licence [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/).
