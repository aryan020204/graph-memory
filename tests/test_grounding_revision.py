"""Grounding-gated revision: a confabulated reply gets rewritten before speaking.

Driven by a mock ChatModel so it's deterministic and model-free.
"""

from brain import HashEmbedder, Mind


class ScriptChat:
    """First reply confabulates; the revision (2nd call) is clean."""

    def __init__(self):
        self.calls = 0

    def generate(self, prompt, *, system=None, temperature=0.7):
        self.calls += 1
        if self.calls == 1:
            return "I remember how your voice was warm and you were smiling at me."
        return "It's good to talk with you."  # the rewrite


def test_confabulated_reply_is_revised():
    chat = ScriptChat()
    mind = Mind(chat=chat, embedder=HashEmbedder())
    mind.suppress_confabulation = True
    r = mind.step("hi there")
    assert r.grounding_revised is True
    assert "voice was warm" not in r.response.lower()
    assert chat.calls == 2  # drafted, then rewritten


def test_clean_reply_is_not_revised():
    class CleanChat:
        def generate(self, prompt, *, system=None, temperature=0.7):
            return "Nice to talk with you. What's on your mind?"

    mind = Mind(chat=CleanChat(), embedder=HashEmbedder())
    r = mind.step("hi there")
    assert r.grounding_revised is False
