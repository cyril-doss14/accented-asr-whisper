"""EdAcc: the Edinburgh International Accents of English Corpus (Hugging Face:
edinburghcstr/edacc). Conversational English from speakers with about 40
self-reported accents, with accent and first-language labels on each segment.

The corpus has a validation and a test split. We fine-tune on validation and
report on test, grouping accents with too few segments into "Other".
"""
NAME = "edinburghcstr/edacc"
SR = 16_000


def load(split: str, max_rows: int | None = None, max_seconds: float = 30.0):
    from datasets import Audio, load_dataset

    ds = load_dataset(NAME, split=split)
    ds = ds.cast_column("audio", Audio(sampling_rate=SR))
    ds = ds.filter(lambda x: x["text"] and len(x["audio"]["array"]) / SR <= max_seconds)
    if max_rows:
        ds = ds.shuffle(seed=42).select(range(min(max_rows, len(ds))))
    return ds


def accent_groups(accents, min_count: int = 30) -> dict:
    from collections import Counter

    c = Counter(accents)
    return {a: (a if c[a] >= min_count else "Other") for a in c}
