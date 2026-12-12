# Whisper Evaluation on EdAcc

An ASR experiment that compares a base Whisper model with an EdAcc fine-tune on held-out speech.

## Key results

<!-- KEY:START -->
| Metric | Value |
|---|---:|
| Quick-run test clips | 80 |
| Base WER | 64.3% |
| Fine-tuned WER | 59.9% |
<!-- KEY:END -->

![Word error rate by accent](results/wer_by_accent.png)

[![GitHub Actions](https://github.com/cyril-doss14/accented-asr-whisper/actions/workflows/ci.yml/badge.svg)](https://github.com/cyril-doss14/accented-asr-whisper/actions/workflows/ci.yml) ![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB) [![MIT licence](https://img.shields.io/badge/Licence-MIT-28704A)](LICENSE)

## Problem

Measure transcription errors by accent and keep a base-model comparison.

## Data

[EdAcc](https://huggingface.co/datasets/edinburghcstr/edacc) provides conversational English, reference transcripts and self-reported accents.

## Approach

Fine-tune on the validation split and evaluate on the test split. Report word error rate (WER) overall and by accent.

## Results

<!-- RESULTS:START -->
EdAcc test set, 80 segments. Overall WER: base **64.3%**, fine-tuned **59.9%**.

| accent         |   segments |   wer_base |   wer_tuned |   change |
|:---------------|-----------:|-----------:|------------:|---------:|
| Kenyan English |         74 |      0.693 |       0.645 |   -0.048 |
| Other          |          6 |      0.116 |       0.116 |    0.000 |


Bounded quick run. Full Colab results are pending. Whisper Tiny was fine-tuned for 10 steps using 40 streamed validation segments (38 train, 2 internal validation) and compared with the base model on the same 80 held-out test segments. The sample contained 74 Kenyan English segments, so the aggregate WER should not be generalised across accents. Three unit tests passed. Run `make quick` to reproduce the configuration.
<!-- RESULTS:END -->

## What I'd do next

Run the full evaluation on a T4 and check coverage by accent and by speaker.

## How to run

For the full comparison, open [the T4 Colab notebook](notebooks/colab_train_eval.ipynb). It runs baseline, training and evaluation and provides an optional publishing cell. The Results section records the scope of the published evaluation. See the [aggregate results by accent](results/wer_by_accent.csv).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
make setup
make run
make test
```

Metrics and charts go to `results/`. Runs update the results in this README.

## What I learned

- I keep the test split separate from training.
- I check who is represented before reading an aggregate WER.
- I keep the base model result so a fine-tuned model has a fair comparison.
