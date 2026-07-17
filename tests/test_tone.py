"""Social tone appraisal + its gentle effect on mood."""

from brain import HashEmbedder, Mind, appraise_tone


def test_politeness_is_positive():
    sig = appraise_tone("thank you so much, I appreciate it")
    assert sig is not None and sig.valence > 0 and sig.label == "warm/polite"


def test_rudeness_is_negative():
    sig = appraise_tone("shut up, you are useless")
    assert sig is not None and sig.valence < 0 and sig.label == "cold/rude"


def test_foul_penalized_even_with_politeness():
    # "a polite person who speaks foully should be penalized" -- markers sum.
    sig = appraise_tone("thanks, you idiot")
    assert sig is not None and sig.valence < 0


def test_neutral_has_no_tone():
    assert appraise_tone("the meeting is at nine tomorrow") is None


def test_single_please_is_only_a_small_nudge():
    sig = appraise_tone("please")
    assert sig is not None and 0 < sig.valence <= 0.2  # gentle, not overwhelming


def test_tone_moves_mood_in_the_mind():
    mind = Mind(chat=_EchoChat(), embedder=HashEmbedder())
    mind.step("thank you so much, that's really kind of you")
    warm = mind.identity.mood
    assert warm > 0
    mind.step("you are useless and stupid")
    assert mind.identity.mood < warm  # rudeness pulled it back down


class _EchoChat:
    def generate(self, prompt, *, system=None, temperature=0.7):
        return "Okay."
