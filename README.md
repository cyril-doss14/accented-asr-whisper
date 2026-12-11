# Accented speech recognition: fine-tuning Whisper

How well does Whisper understand English across accents, and does a short fine-tune on accented conversational speech close the gap? This project measures **word error rate (WER) by accent** before and after fine-tuning.

## Data

[EdAcc](https://huggingface.co/datasets/edinburghcstr/edacc), the Edinburgh International Accents of English Corpus: conversational English recorded over video calls, from speakers with about 40 self-reported accents (Scottish, Nigerian, Indian, Jamaican, Kenyan and more), each segment labelled with accent and first language. It's free on Hugging Face and downloads on first run.

- **Fine-tune** on the validation split (5% held out for early stopping).
- **Report** on the test split, so the numbers are never from data the model saw.
- Accents with fewer than 30 test segments are grouped as "Other".

## Run it

A GPU is strongly recommended for training: a free Google Colab T4 trains `whisper-small` in about an hour. In Colab: clone the repo, `pip install -r requirements.txt`, then run the steps below.

```bash
make setup
make quick      # tiny model, small sample: checks the whole pipeline in minutes (CPU OK)
make baseline   # WER by accent for whisper-small out of the box
make train      # fine-tune whisper-small on EdAcc validation (GPU)
make eval       # base vs fine-tuned, writes results/ and updates this README
make test
```

## Results

<!-- RESULTS:START -->
_Run `make eval` after training to fill this section with your numbers._
<!-- RESULTS:END -->

## What WER means here

WER = (substitutions + deletions + insertions) / words in the reference, after lower-casing and removing punctuation and annotation tags like `<laugh>`. Lower is better. Conversational speech is hard, so expect much higher WER here than on read speech such as LibriSpeech.
