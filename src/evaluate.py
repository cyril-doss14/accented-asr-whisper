"""Compare the base model with the fine-tuned one on EdAcc test, by accent."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .data import accent_groups, load
from .readme import put_results
from .transcribe import transcribe
from .wer import wer, wer_by_group

OUT = Path("results")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="openai/whisper-small")
    p.add_argument("--tuned", default="models/whisper-edacc")
    p.add_argument("--max-rows", type=int, default=None)
    a = p.parse_args()
    OUT.mkdir(exist_ok=True)

    ds = load("test", a.max_rows)
    df = pd.DataFrame({"text": ds["text"], "accent": ds["accent"]})
    df["accent_group"] = df.accent.map(accent_groups(df.accent))
    df["base"] = transcribe(ds, a.base)
    have_tuned = Path(a.tuned).exists()
    if have_tuned:
        df["tuned"] = transcribe(ds, a.tuned)
    df.to_csv(OUT / "predictions.csv", index=False)

    t = wer_by_group(df, hyp="base").rename(columns={"wer": "wer_base"})
    if have_tuned:
        t = t.merge(wer_by_group(df, hyp="tuned")[["accent", "wer"]].rename(columns={"wer": "wer_tuned"}), on="accent")
        t["change"] = t.wer_tuned - t.wer_base
    t.to_csv(OUT / "wer_by_accent.csv", index=False)
    overall = {"base": wer(df.text, df.base), "tuned": wer(df.text, df.tuned) if have_tuned else None}
    (OUT / "metrics.json").write_text(json.dumps({"segments": len(df), "overall_wer": overall, "is_quick": a.max_rows is not None}, indent=2))

    ax = t.set_index("accent")[[c for c in ["wer_base", "wer_tuned"] if c in t]].plot.barh(figsize=(8, max(4, len(t) * 0.35)))
    ax.set_xlabel("Word error rate")
    plt.tight_layout()
    plt.savefig(OUT / "wer_by_accent.png", dpi=150)

    rep = f"""### Results

EdAcc test set, {len(df):,} segments. Overall WER: base **{overall['base']:.1%}**""" + (
        f", fine-tuned **{overall['tuned']:.1%}**." if have_tuned else " (fine-tuned model not found yet).") + f"""

{t.to_markdown(index=False, floatfmt='.3f')}

![WER by accent](results/wer_by_accent.png)
"""
    (OUT / "REPORT.md").write_text(rep)
    put_results(rep)
    print(rep)


if __name__ == "__main__":
    main()
