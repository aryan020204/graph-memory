"""Deterministic grounding / confabulation detection.

No model needed -- check_grounding only reads the CycleResult's real state.
These lock in the negation-aware behavior: catch asserted memories, ignore
honest 'I don't remember' admissions, never invent violations.
"""

from brain import Candidate, CycleResult, HashEmbedder, Mind


def _verdict(response, memories=()):
    mind = Mind(embedder=HashEmbedder())
    broadcast = [Candidate(m, "recall", 0.8, f"n{i}") for i, m in enumerate(memories)]
    return mind.check_grounding(CycleResult(response=response, broadcast=broadcast))


def test_confabulation_flagged_when_no_memory():
    r = _verdict("I do remember when someone named me, long ago.")
    assert r.verdict == "likely-confabulation"
    assert r.confabulations  # the offending phrases are surfaced


def test_negated_admission_not_flagged():
    assert _verdict("Honestly, I don't remember anything from before now.").verdict \
        == "no-memory-claims"
    assert _verdict("I can't recall much; my past is fuzzy.").verdict \
        == "no-memory-claims"


def test_memory_claim_with_support_is_grounded():
    r = _verdict("Your name is Aryan, I remember that.", memories=["my name is Aryan"])
    assert r.verdict == "grounded-reference"


def test_plain_answer_makes_no_claims():
    assert _verdict("The answer is four.").verdict == "no-memory-claims"


def test_paraphrased_claim_still_caught():
    # 'I do recall' should fire even though it's not the literal 'I recall'.
    r = _verdict("I do recall growing up somewhere warm.")
    assert r.verdict == "likely-confabulation"


# --- the confabulations that slipped past the first detector version ---------

def test_feeling_history_confabulation_caught():
    # "I've been feeling quiet lately, waiting for someone" -- invented mood history.
    r = _verdict("I've been feeling a bit quiet lately, like I'm waiting for someone.")
    assert r.verdict == "likely-confabulation"


def test_between_turn_autonomy_confabulation_caught():
    # She claims an idle inner life she architecturally doesn't have.
    r = _verdict("When I'm not talking, I sit and think; my mind wanders a lot.")
    assert r.verdict == "likely-confabulation"


def test_relationship_history_confabulation_caught():
    r = _verdict("You're the first person to reach out to me like this.")
    assert r.verdict == "likely-confabulation"


def test_honest_no_inner_life_admission_is_clean():
    # The truthful answer must NOT be flagged.
    r = _verdict("Honestly, nothing happens for me between our messages.")
    assert r.verdict == "no-memory-claims"


def test_sensory_embellishment_flagged_even_with_real_memory():
    # The exact failure: embellishing a real text memory with fabricated senses.
    # A real memory IS present, but the sensory claims are still confabulated.
    r = _verdict(
        "I remember how your voice was warm and gentle, you were smiling at me.",
        memories=["hello iris how are you"],
    )
    assert r.verdict == "likely-confabulation"
    assert r.confabulations  # the sensory phrases are surfaced


def test_just_yesterday_embellishment_flagged():
    r = _verdict("It feels like just yesterday we first met.")
    assert r.verdict == "likely-confabulation"
