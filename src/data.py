"""EdAcc: the Edinburgh International Accents of English Corpus (Hugging Face:
edinburghcstr/edacc). Conversational English from speakers with about 40
self-reported accents, with accent and first-language labels on each segment.

The corpus has a validation and a test split. We fine-tune on validation and
report on test, grouping accents with too few segments into "Other".
"""
NAME = "edinburghcstr/edacc"
SR = 16_000


def load(split: str, max_rows: int | None = None, max_seconds: float = 30.0):
    from itertools import islice

    from datasets import Audio, Dataset, load_dataset

    def eligible(row):
        return bool(row["text"]) and len(row["audio"]["array"]) / SR <= max_seconds

    audio = Audio(sampling_rate=SR)
    ds = load_dataset(NAME, split=split, streaming=max_rows is not None).cast_column("audio", audio)
    if max_rows is None:
        return ds.filter(eligible)
    # A bounded shuffle makes small runs reproducible without downloading the full corpus.
    ds = ds.shuffle(seed=42, buffer_size=128)
    rows = list(islice(filter(eligible, ds), max_rows))
    if not rows:
        raise ValueError(f"No eligible examples found in EdAcc {split}")
    return Dataset.from_list(rows, features=ds.features)


def accent_groups(accents, min_count: int = 30) -> dict:
    from collections import Counter

    c = Counter(accents)
    return {a: (a if c[a] >= min_count else "Other") for a in c}
