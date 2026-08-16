"""
features.py
------------
This is the "data mining" heart of the project.

Instead of asking an AI model "is this true or false", we mine a set of
measurable, explainable signals from the raw text - the same kind of
signals a careful human fact-checker would notice. Every function here
returns a plain number, so the whole article can be turned into a
"fingerprint" vector that can be compared, clustered, and scored.

Design principle: every single feature must be explainable in one plain
English sentence to a non-technical person. If we can't explain it simply,
we don't use it.
"""

import re

# ---------------------------------------------------------------------
# Reference word lists used to mine patterns.
# These are intentionally small, curated, and explainable - not a
# black-box embedding. That's what makes the output defensible.
# ---------------------------------------------------------------------

EMOTIONAL_WORDS = {
    "shocking", "outrageous", "unbelievable", "bombshell", "explosive",
    "scandal", "conspiracy", "cover-up", "coverup", "secret", "exposed",
    "destroyed", "slams", "blasts", "devastating", "terrifying",
    "horrifying", "insane", "crazy", "epic", "meltdown", "disaster",
    "chaos", "furious", "shameful", "disgusting", "evil", "corrupt",
    "traitor", "treason", "hoax", "fraud", "rigged", "banned",
    "silenced", "censored", "wake up", "they don't want you to know",
}

HEDGING_WORDS = {
    "reportedly", "allegedly", "according to", "sources say",
    "may", "might", "could", "appears to", "suggests", "estimated",
}

SOURCE_MARKERS = {
    "according to", "study published in", "study found", "researchers at",
    "professor of", "university of", "reuters", "associated press",
    "confirmed by", "data from", "survey by", "report by", "spokesperson",
    "told reporters", "in a statement", "peer-reviewed", "journal of",
}

SUPERLATIVE_PATTERN = re.compile(
    r"\b(best|worst|biggest|greatest|never before|first ever|"
    r"most .*? (ever|in history)|unprecedented|historic)\b",
    re.IGNORECASE,
)


def _sentences(text: str):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def _words(text: str):
    return re.findall(r"[A-Za-z']+", text)


def extract_features(title: str, text: str) -> dict:
    """
    Turns raw article text into a dictionary of named, explainable
    numeric features - the article's "fingerprint".
    """
    full_text = f"{title}. {text}"
    words = _words(full_text)
    sentences = _sentences(text)
    n_words = max(len(words), 1)
    n_sentences = max(len(sentences), 1)

    # --- Punctuation / tone signals ---
    exclamation_count = full_text.count("!")
    question_count = full_text.count("?")
    caps_words = [w for w in words if len(w) > 2 and w.isupper()]
    caps_ratio = len(caps_words) / n_words

    # --- Emotional / manipulative language ---
    lower_text = full_text.lower()
    emotional_hits = sum(lower_text.count(term) for term in EMOTIONAL_WORDS)
    superlative_hits = len(SUPERLATIVE_PATTERN.findall(full_text))

    # --- Sourcing signals (the strongest credibility indicator) ---
    source_hits = sum(lower_text.count(term) for term in SOURCE_MARKERS)
    hedge_hits = sum(lower_text.count(term) for term in HEDGING_WORDS)
    quote_count = full_text.count('"') // 2

    # --- Structural signals ---
    avg_sentence_length = n_words / n_sentences
    title_len = len(_words(title))
    title_has_emotional = any(term in title.lower() for term in EMOTIONAL_WORDS)

    return {
        "exclamation_count": exclamation_count,
        "question_count": question_count,
        "caps_ratio": round(caps_ratio, 4),
        "emotional_word_hits": emotional_hits,
        "superlative_hits": superlative_hits,
        "source_marker_hits": source_hits,
        "hedge_word_hits": hedge_hits,
        "quote_count": quote_count,
        "avg_sentence_length": round(avg_sentence_length, 2),
        "title_length": title_len,
        "title_has_emotional_word": int(title_has_emotional),
        "word_count": n_words,
    }


def explain_feature(name: str, value) -> str:
    """Plain-English one-liner for a mined feature - used in the UI."""
    explanations = {
        "exclamation_count": f"Uses {value} exclamation mark(s)",
        "question_count": f"Uses {value} question mark(s)",
        "caps_ratio": f"{value*100:.1f}% of words are in ALL CAPS",
        "emotional_word_hits": f"Contains {value} emotionally charged word(s)/phrase(s)",
        "superlative_hits": f"Uses {value} extreme/superlative claim(s) (e.g. 'unprecedented', 'biggest ever')",
        "source_marker_hits": f"References a named source or study {value} time(s)",
        "hedge_word_hits": f"Uses {value} hedging phrase(s) (e.g. 'reportedly', 'sources say')",
        "quote_count": f"Contains {value} direct quote(s)",
        "avg_sentence_length": f"Average sentence length is {value} words",
        "title_has_emotional_word": "Headline uses emotionally charged language" if value else "Headline is emotionally neutral",
    }
    return explanations.get(name, f"{name}: {value}")