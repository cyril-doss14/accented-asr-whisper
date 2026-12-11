"""Word error rate overall and by accent, on normalised text."""
import re

import jiwer
import pandas as pd

_space = re.compile(r"\s+")
_punct = re.compile(r"[^\w\s']")


def normalise(t: str) -> str:
    """Lower-case, drop punctuation and filler marks so WER counts real word errors."""
    t = str(t).lower()
    t = re.sub(r"<[^>]+>|\[[^\]]+\]", " ", t)  # tags like <laugh> or [noise]
    t = _punct.sub(" ", t)
    return _space.sub(" ", t).strip()


def wer(refs, hyps) -> float:
    pairs = [(normalise(r), normalise(h)) for r, h in zip(refs, hyps) if normalise(r)]
    if not pairs:
        return float("nan")
    r, h = zip(*pairs)
    return float(jiwer.wer(list(r), list(h)))


def wer_by_group(df: pd.DataFrame, ref="text", hyp="pred", group="accent_group") -> pd.DataFrame:
    rows = [{"accent": g, "segments": len(d), "wer": wer(d[ref], d[hyp])} for g, d in df.groupby(group)]
    return pd.DataFrame(rows).sort_values("wer", ascending=False).reset_index(drop=True)
