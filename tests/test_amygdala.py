"""Amygdala: fast appraisal, one-shot conditioning, extinction.

Uses the lexical HashEmbedder so matches are driven by shared tokens and stay
deterministic. Patterns are conditioned on text that shares words with the test
stimuli.
"""

from brain import Amygdala, HashEmbedder


def _amy(**kw):
    # No innate seeds by default in tests -> full control over what's learned.
    return Amygdala(HashEmbedder(), threshold=0.3, seed_innate=False, **kw)


def test_no_patterns_means_no_signal():
    amy = _amy()
    sig = amy.appraise("a snake is in the grass")
    assert sig.matched is False
    assert sig.arousal == 0.0


def test_one_shot_conditioning():
    # A single exposure is enough -- no repetition, unlike Hebbian learning.
    amy = _amy()
    amy.condition("snake bite venom danger", valence=-0.9)
    sig = amy.appraise("a snake with venom nearby")
    assert sig.matched is True
    assert sig.valence < 0
    assert sig.arousal > 0


def test_neutral_input_does_not_fire():
    amy = _amy()
    amy.condition("snake bite venom danger", valence=-0.9)
    sig = amy.appraise("a pleasant walk in sunshine")
    assert sig.matched is False


def test_positive_valence_pattern():
    amy = _amy()
    amy.condition("cake party celebration gift", valence=0.8)
    sig = amy.appraise("a birthday party with cake")
    assert sig.matched is True
    assert sig.valence > 0


def test_extinction_weakens_response():
    amy = _amy()
    amy.condition("snake bite venom danger", valence=-0.9)
    before = amy.appraise("snake venom").arousal
    weakened = amy.extinguish("snake venom", factor=0.25)
    assert weakened >= 1
    after = amy.appraise("snake venom").arousal
    assert after < before


def test_innate_seeds_present():
    amy = Amygdala(HashEmbedder(), seed_innate=True)
    assert len(amy) >= 4
