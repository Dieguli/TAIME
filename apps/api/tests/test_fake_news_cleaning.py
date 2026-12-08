"""Fake-news text cleaning: the Reuters dateline must not survive as a label shortcut."""

import pandas as pd
import pytest

pytest.importorskip("transformers")
from taime_api.training import fake_news_transformer as fn  # noqa: E402


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("WASHINGTON (Reuters) - The committee met.", "The committee met."),
        ("NEW YORK/LONDON (Reuters) - Markets rose.", "Markets rose."),
        ("SAN JUAN, Puerto Rico (Reuters) – Power returned.", "Power returned."),
        ("(Reuters) - Officials said nothing.", "Officials said nothing."),
        (
            "(Corrects title in paragraph 2.) WASHINGTON (Reuters) - A former official spoke.",
            "(Corrects title in paragraph 2.) WASHINGTON A former official spoke.",
        ),
    ],
)
def test_reuters_dateline_is_removed(raw, expected):
    assert fn._clean_reuters_prefix(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "Plain article text with no dateline at all.",
        "BREAKING: a headline in capitals followed by text.",
        "",
    ],
)
def test_text_without_dateline_is_unchanged(raw):
    assert fn._clean_reuters_prefix(raw) == raw.strip()


def test_loader_strips_marker_from_every_class(tmp_path):
    pd.DataFrame(
        {
            "title": ["Fake story", "Fake echo"],
            "text": ["Shocking claim here.", "PARIS (Reuters) - Copied wire text."],
        }
    ).to_csv(tmp_path / "Fake.csv", index=False)
    pd.DataFrame(
        {
            "title": ["Real story", "Real story 2"],
            "text": [
                "WASHINGTON (Reuters) - The vote passed.",
                "BERLIN (Reuters) - Talks resumed.",
            ],
        }
    ).to_csv(tmp_path / "True.csv", index=False)

    df = fn._load_fake_news_dataframe(tmp_path)

    assert len(df) == 4
    assert not df["combined_text"].str.contains("(Reuters)", regex=False).any()
