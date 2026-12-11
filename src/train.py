"""Fine-tune Whisper on EdAcc's validation split.

Default is whisper-small, which fits a free Colab T4 with fp16. Use
--model openai/whisper-tiny for a quick run on a laptop.
"""
import argparse
from dataclasses import dataclass

import torch
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration,
                          WhisperProcessor)

from .data import load


@dataclass
class Collator:
    proc: WhisperProcessor

    def __call__(self, feats):
        x = self.proc.feature_extractor.pad([{"input_features": f["input_features"]} for f in feats], return_tensors="pt")
        y = self.proc.tokenizer.pad([{"input_ids": f["labels"]} for f in feats], return_tensors="pt")
        labels = y["input_ids"].masked_fill(y.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.proc.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")).all():
            labels = labels[:, 1:]
        x["labels"] = labels
        return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="openai/whisper-small")
    p.add_argument("--out", default="models/whisper-edacc")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    a = p.parse_args()
    checkpoint_steps = min(500, a.steps)

    proc = WhisperProcessor.from_pretrained(a.model, language="english", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(a.model)
    model.generation_config.language, model.generation_config.task = "english", "transcribe"
    model.generation_config.forced_decoder_ids = None

    ds = load("validation", a.max_rows)

    def prep(b):
        b["input_features"] = proc.feature_extractor(b["audio"]["array"], sampling_rate=16_000).input_features[0]
        b["labels"] = proc.tokenizer(b["text"]).input_ids
        return b

    ds = ds.map(prep, remove_columns=ds.column_names)
    split = ds.train_test_split(test_size=0.05, seed=42)
    args = Seq2SeqTrainingArguments(
        output_dir=a.out, per_device_train_batch_size=a.batch_size, gradient_accumulation_steps=1,
        learning_rate=1e-5, warmup_steps=min(200, a.steps // 10), max_steps=a.steps, fp16=torch.cuda.is_available(),
        eval_strategy="steps", eval_steps=checkpoint_steps, save_steps=checkpoint_steps, logging_steps=50,
        per_device_eval_batch_size=min(8, a.batch_size), predict_with_generate=False, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", report_to=[],
    )
    tr = Seq2SeqTrainer(model=model, args=args, train_dataset=split["train"], eval_dataset=split["test"],
                        data_collator=Collator(proc))
    tr.train()
    tr.save_model(a.out)
    proc.save_pretrained(a.out)
    print(f"Saved to {a.out}")


if __name__ == "__main__":
    main()
