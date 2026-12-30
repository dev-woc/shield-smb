"""Transcript intent / scam-pattern classifier.

Features are a small hand-written lexicon of phrases for each of the four
tactics named in the PRD (urgency, payment_redirection, secrecy, authority),
stacked with word 1-2-gram TF-IDF, feeding a balanced logistic regression.
The lexicon doubles as the basis for :func:`explain`.

The lexicon must be built and audited from train-split scripts only
(`scripts/intent_corpus/scripts.jsonl` rows whose scenario is "train" per
`scripts/intent_corpus/split.json`) -- never from eval-only terms, which
would leak eval signal into a feature that looks hand-written and innocuous.
"""

from __future__ import annotations

import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

TACTIC_ORDER: tuple[str, ...] = ("urgency", "payment_redirection", "secrecy", "authority")

TACTIC_LEXICON: dict[str, tuple[str, ...]] = {
    "urgency": (
        "right now",
        "within the hour",
        "immediately",
        "this instant",
        "this minute",
        "urgent",
    ),
    "payment_redirection": (
        "gift card",
        "gift cards",
        "new account",
        "wired",
    ),
    "secrecy": (
        "don't tell",
        "keep this between us",
        "keep it quiet",
        "don't mention",
        "don't discuss",
        "confidential",
    ),
    "authority": (
        "this is the ceo",
        "i'm the ceo",
        "irs",
        "legal department",
        "social security administration",
    ),
}

_LEXICON_PATTERNS: dict[str, re.Pattern[str]] = {
    phrase: re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE)
    for phrases in TACTIC_LEXICON.values()
    for phrase in phrases
}

DEFAULT_THRESHOLD = 0.5
_THRESHOLD_GRID = np.linspace(0.1, 0.9, 17)
_SCAM_LABEL = "scam"


def _tactic_counts(text: str) -> list[float]:
    return [
        float(
            sum(
                len(_LEXICON_PATTERNS[phrase].findall(text))
                for phrase in TACTIC_LEXICON[tactic]
            )
        )
        for tactic in TACTIC_ORDER
    ]


def explain(text: str) -> dict[str, list[str]]:
    """Return the matched lexicon phrases per tactic for ``text``."""
    return {
        tactic: [phrase for phrase in phrases if _LEXICON_PATTERNS[phrase].search(text)]
        for tactic, phrases in TACTIC_LEXICON.items()
    }


class _TacticCountFeaturizer(BaseEstimator, TransformerMixin):
    """Dense count-per-tactic feature block, for use inside a FeatureUnion."""

    def fit(self, X, y=None):  # noqa: N803 - sklearn convention
        return self

    def transform(self, X):  # noqa: N803 - sklearn convention
        return np.array([_tactic_counts(text) for text in X], dtype=np.float64)


def _build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        ("tactics", _TacticCountFeaturizer()),
                        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
                    ]
                ),
            ),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]
    )


class IntentClassifier:
    """Scam-vs-legit classifier over call transcripts (or raw scripts)."""

    def __init__(self, threshold: float = DEFAULT_THRESHOLD) -> None:
        self.threshold = threshold
        self._pipeline = _build_pipeline()
        self._fitted = False

    def fit(self, texts: list[str], labels: list[str]) -> IntentClassifier:
        """Fit the classifier and pick a decision threshold, both on ``texts`` only.

        The threshold is chosen via cross-validated predictions on this same
        data (train split); it is never tuned against held-out eval data.
        """
        y = [1 if label == _SCAM_LABEL else 0 for label in labels]
        self._pipeline.fit(texts, y)
        self._fitted = True
        self.threshold = self._pick_threshold(texts, y)
        return self

    def _pick_threshold(self, texts: list[str], y: list[int]) -> float:
        counts = np.bincount(y, minlength=2)
        n_splits = min(5, int(counts.min()))
        if n_splits < 2:
            return DEFAULT_THRESHOLD

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        probs = cross_val_predict(_build_pipeline(), texts, y, cv=cv, method="predict_proba")[:, 1]

        best_threshold, best_f1 = DEFAULT_THRESHOLD, -1.0
        for candidate in _THRESHOLD_GRID:
            preds = (probs >= candidate).astype(int)
            score = f1_score(y, preds, zero_division=0)
            if score > best_f1:
                best_f1, best_threshold = score, float(candidate)
        return best_threshold

    def risk_score(self, text: str) -> float:
        """Return P(scam) for ``text``, in [0, 1]."""
        if not self._fitted:
            raise RuntimeError("IntentClassifier.fit() must be called before risk_score()")
        proba = self._pipeline.predict_proba([text])[0]
        classes = list(self._pipeline.classes_)
        return float(proba[classes.index(1)])

    def predict_label(self, text: str) -> str:
        return _SCAM_LABEL if self.risk_score(text) >= self.threshold else "legit"

    def explain(self, text: str) -> dict[str, list[str]]:
        """Return the matched lexicon phrases per tactic for ``text``."""
        return explain(text)
