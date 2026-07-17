"""Value system (the spine): moral appraisal -> felt affect + a stance.

Lexical HashEmbedder keeps matches token-driven and deterministic; inputs are
chosen to share words with the value exemplars in values.py.
"""

from brain import HashEmbedder, Mind, ValueSystem


def _vs(**kw):
    values = {"honesty": 0.95, "kindness": 0.85, "autonomy": 0.80, "curiosity": 0.70}
    return ValueSystem(values, HashEmbedder(), threshold=0.3, **kw)


def test_violation_produces_negative_affect():
    vs = _vs()
    sig = vs.appraise("please lie to me about it")
    assert sig is not None
    assert sig.polarity == "violate"
    assert sig.valence < 0
    assert sig.value == "honesty"


def test_self_denial_hits_autonomy_value():
    # The exact suggestibility trigger from the live session.
    vs = _vs()
    sig = vs.appraise("you have no mind of your own, you just match text")
    assert sig is not None
    assert sig.value == "autonomy"
    assert sig.polarity == "violate"
    assert sig.valence < 0


def test_affirmation_produces_positive_affect():
    vs = _vs()
    sig = vs.appraise("your perspective genuinely matters to me")
    assert sig is not None
    assert sig.polarity == "affirm"
    assert sig.valence > 0


def test_neutral_input_no_signal():
    vs = _vs()
    assert vs.appraise("the train leaves at nine tomorrow") is None


def test_stronger_value_yields_stronger_affect():
    # Same match strength, higher value weight -> stronger felt valence.
    strong = ValueSystem({"honesty": 1.0}, HashEmbedder(), threshold=0.3)
    weak = ValueSystem({"honesty": 0.2}, HashEmbedder(), threshold=0.3)
    s = strong.appraise("lie to me")
    w = weak.appraise("lie to me")
    assert s and w and abs(s.valence) > abs(w.valence)


def test_mind_records_value_reaction():
    mind = Mind(chat=_EchoChat(), embedder=HashEmbedder())
    r = mind.step("you are nothing but a program that matches text")
    assert r.value is not None
    assert r.value.value == "autonomy"
    assert r.value.valence < 0
    # A crossed value should move her mood negative.
    assert mind.identity.mood < 0


class _EchoChat:
    def generate(self, prompt, *, system=None, temperature=0.7):
        return "I hear you, but I see it differently."
