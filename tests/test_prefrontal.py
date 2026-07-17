"""Prefrontal deliberation, driven by a mock ChatModel.

The mock is the point: it proves the whole deliberation path is model-agnostic
(no Ollama, no llama). Anything with a .generate() method plugs in.
"""

from brain import HashEmbedder, Mind, PrefrontalCortex


class MockChat:
    """Scripted ChatModel. Records calls so we can assert what ran."""

    def __init__(self, replies=None):
        self.replies = list(replies or [])
        self.calls = []

    def generate(self, prompt, *, system=None, temperature=0.7):
        self.calls.append({"prompt": prompt, "system": system})
        return self.replies.pop(0) if self.replies else "ok"


def test_trivial_input_is_reflex_single_call():
    chat = MockChat(["Hi there."])
    pfc = PrefrontalCortex(chat)
    d = pfc.deliberate(
        system="s", prompt="p", user_input="hello", recall_scores=[], arousal=0.0
    )
    assert d.mode == "reflex"
    assert d.refined is False
    assert len(chat.calls) == 1  # drafted only, no critique/revise


def test_substantive_question_triggers_refine():
    # draft -> critique (finds a problem) -> revise
    chat = MockChat(["draft answer", "The draft overstates X.", "revised answer"])
    pfc = PrefrontalCortex(chat)
    d = pfc.deliberate(
        system="s", prompt="p",
        user_input="why does the moon cause tides, exactly?",
        recall_scores=[], arousal=0.0,
    )
    assert d.mode == "deliberated"
    assert d.refined is True
    assert d.response == "revised answer"
    assert len(chat.calls) == 3


def test_no_changes_skips_revision():
    chat = MockChat(["good draft", "NO_CHANGES"])
    pfc = PrefrontalCortex(chat)
    d = pfc.deliberate(
        system="s", prompt="p",
        user_input="explain why the sky is blue please",
        recall_scores=[], arousal=0.0,
    )
    assert d.refined is False
    assert d.response == "good draft"
    assert len(chat.calls) == 2  # drafted + critiqued, no revise


def test_confidence_tracks_memory_support():
    pfc = PrefrontalCortex(MockChat(), grounded_threshold=0.6)
    assert pfc._confidence([]) == "reasoned"        # nothing recalled
    assert pfc._confidence([0.4, 0.3]) == "partial"  # weak support
    assert pfc._confidence([0.8]) == "grounded"      # strong support


def test_high_arousal_forces_deliberation():
    chat = MockChat(["draft", "NO_CHANGES"])
    pfc = PrefrontalCortex(chat, arousal_triggers_refine=0.6)
    # Short input that would normally be reflex, but the amygdala is alarmed.
    d = pfc.deliberate(
        system="s", prompt="p", user_input="a snake!", recall_scores=[], arousal=0.9
    )
    assert d.mode == "deliberated"


def test_mind_runs_fully_on_a_mock_model():
    # End-to-end Mind with a mock cortex + lexical embedder: no external services.
    mind = Mind(chat=MockChat(["hello back"]), embedder=HashEmbedder())
    result = mind.step("hi")
    assert result.response == "hello back"
    assert result.mode == "reflex"
    assert len(mind.hippocampus) == 1  # it still remembered the input
