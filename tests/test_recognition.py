"""Pattern completion: 'this is like before' recognition.

Lexical HashEmbedder keeps similarity token-driven and deterministic.
"""

from brain import Hippocampus, HashEmbedder


def _hip():
    return Hippocampus(embedder=HashEmbedder(), sim_threshold=0.2)


def test_strong_resemblance_is_recognized():
    h = _hip()
    h.add("the dog barked loudly at the mailman")
    sig = h.recognize("the dog barked loudly at the mailman again", threshold=0.6)
    assert sig is not None
    assert "dog barked" in sig.resembles.content
    assert sig.similarity >= 0.6


def test_weak_resemblance_not_recognized():
    h = _hip()
    h.add("the dog barked loudly at the mailman")
    assert h.recognize("quantum chromodynamics lecture notes", threshold=0.6) is None


def test_recognition_excludes_live_conversation():
    # If the only match is something in the current conversation, that's not
    # "before" -- it must be skipped.
    h = _hip()
    h.add("i love hiking in the mountains")
    excl = {"i love hiking in the mountains"}
    assert h.recognize("i love hiking in the mountains", threshold=0.6,
                       exclude_texts=excl) is None


def test_established_pattern_feels_more_familiar():
    h = _hip()
    nid = h.add("we talked about my fear of flying")
    # Simulate an established, oft-recalled pattern.
    h.get(nid).access_count = 10
    h.get(nid).schema_count = 4
    sig = h.recognize("we talked about my fear of flying", threshold=0.6)
    assert sig is not None
    assert sig.familiarity > sig.similarity  # boosted by how established it is


def test_empty_memory_recognizes_nothing():
    assert _hip().recognize("anything at all", threshold=0.6) is None
