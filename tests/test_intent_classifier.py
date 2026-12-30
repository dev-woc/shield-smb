"""Tests for shield_smb.intent.classifier, fit on a small in-test fixture."""

from __future__ import annotations

from shield_smb.intent.classifier import IntentClassifier

_SCAM_TEXTS = [
    "This is the CEO. I need five hundred dollars in gift cards right now, "
    "and don't tell anyone else about this.",
    "This is the IRS. Pay immediately by wire or a warrant will be issued within the hour.",
    "This is the legal department. Wire the money right now or we file a lawsuit immediately.",
    "This is the CEO calling, I need a new account set up for a wire "
    "transfer right now, keep this confidential.",
]
_LEGIT_TEXTS = [
    "Hi, this is the delivery company confirming your package arrives tomorrow afternoon.",
    "This is HR following up about your benefits enrollment, no rush at all.",
    "This is the accountant calling to schedule a review of your tax documents next month.",
    "Hi, just calling to confirm the meeting time for next week's planning session.",
]


def _fit_classifier() -> IntentClassifier:
    texts = _SCAM_TEXTS + _LEGIT_TEXTS
    labels = ["scam"] * len(_SCAM_TEXTS) + ["legit"] * len(_LEGIT_TEXTS)
    return IntentClassifier().fit(texts, labels)


def test_scam_script_scores_higher_than_legit_script():
    clf = _fit_classifier()
    scam_score = clf.risk_score("This is the CEO. I need gift cards right now, don't tell anyone.")
    legit_score = clf.risk_score("Hi, just calling to confirm next week's delivery time.")
    assert 0.0 <= scam_score <= 1.0
    assert 0.0 <= legit_score <= 1.0
    assert scam_score > legit_score


def test_explain_finds_authority_phrase():
    clf = _fit_classifier()
    explanation = clf.explain("This is the CEO and this is urgent, pay the IRS right now.")
    assert "this is the ceo" in explanation["authority"] or "irs" in explanation["authority"]
    assert explanation["urgency"]  # "right now" should match


def test_risk_score_requires_fit():
    clf = IntentClassifier()
    try:
        clf.risk_score("anything")
    except RuntimeError:
        pass
    else:
        raise AssertionError("risk_score() should raise before fit()")
