import pandas as pd

from src.data import accent_groups
from src.wer import normalise, wer, wer_by_group


def test_normalise():
    assert normalise("Hello, World! <laugh> [noise]") == "hello world"


def test_wer_values():
    assert wer(["the cat sat"], ["the cat sat"]) == 0
    assert abs(wer(["the cat sat"], ["the dog sat"]) - 1 / 3) < 1e-9


def test_groups_and_table():
    g = accent_groups(["Scottish"] * 40 + ["Welsh"] * 3, min_count=30)
    assert g["Scottish"] == "Scottish" and g["Welsh"] == "Other"
    df = pd.DataFrame({"text": ["a b", "c d", "e f"], "pred": ["a b", "c x", "y z"], "accent_group": ["A", "A", "B"]})
    t = wer_by_group(df)
    assert t.iloc[0].accent == "B" and t.iloc[0].wer == 1.0
