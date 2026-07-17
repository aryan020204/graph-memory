"""Prefrontal cortex: deliberation, not reflex.

Without this, the mind answers in a single pass -- whatever the language cortex
blurts first. The PFC adds the executive layer a person has: it judges whether
it actually *knows* something (from memory) or is reasoning from general priors,
and for anything non-trivial it drafts, critiques its own draft, and revises
before speaking. Trivial or social input skips straight through -- you don't
deliberate over saying hello.

Two ideas from the design (ARCHITECTURE.md), made concrete:
  * known vs. unknown -- confidence is tied to whether memory actually backs the
    answer, so the mind can be honestly uncertain instead of confidently wrong;
  * Self-Refine -- a gated critique/revise pass, which doubles as a confabulation
    guard (the critic is told to strip claims the memories don't support).

Model-agnostic: everything here runs against the ChatModel interface, so the
same deliberation works on any backend.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .llm import ChatModel

_REASONING_HINTS = (
    "why", "how", "explain", "should", "what if", "compare", "difference",
    "because", "reason", "decide", "pros", "cons", "opinion", "think about",
)

_CRITIC_SYSTEM = (
    "You are the self-critical faculty of a mind reviewing its own draft reply "
    "before it speaks. Be terse and concrete. List only real problems: factual "
    "errors, claims NOT supported by the listed memories, invented experiences "
    "or backstory, overconfidence where it should be uncertain, or missing the "
    "actual question. If the draft is already accurate and honest, reply with "
    "exactly NO_CHANGES and nothing else."
)


@dataclass
class DeliberationResult:
    response: str
    mode: str          # 'reflex' (single pass) | 'deliberated' (critique+revise)
    confidence: str    # 'grounded' | 'partial' | 'reasoned'
    refined: bool
    critique: Optional[str] = None


class PrefrontalCortex:
    def __init__(
        self,
        chat: ChatModel,
        *,
        grounded_threshold: float = 0.6,
        arousal_triggers_refine: float = 0.6,
    ):
        self.chat = chat
        self.grounded_threshold = grounded_threshold
        self.arousal_triggers_refine = arousal_triggers_refine

    def _confidence(self, recall_scores: list[float]) -> str:
        """Known vs. unknown: is the answer backed by memory, or reasoned from priors?"""
        if not recall_scores:
            return "reasoned"        # nothing recalled -> general reasoning, be humble
        if max(recall_scores) >= self.grounded_threshold:
            return "grounded"        # strong memory match -> the mind actually knows
        return "partial"             # weak match -> some support, not solid

    def _should_deliberate(self, user_input: str, arousal: float) -> bool:
        # Amygdala override first: if it feels charged, deliberate even on a
        # short cry ("a snake!") -- alarm should engage, not skip, the executive.
        if arousal >= self.arousal_triggers_refine:
            return True
        t = user_input.lower().strip()
        words = t.split()
        if len(words) <= 3:                       # greetings, one-liners -> reflex
            return False
        if "?" in t and len(words) >= 5:
            return True
        return any(h in t for h in _REASONING_HINTS)

    def deliberate(
        self,
        *,
        system: str,
        prompt: str,
        user_input: str,
        recall_scores: list[float],
        arousal: float = 0.0,
    ) -> DeliberationResult:
        confidence = self._confidence(recall_scores)
        draft = self.chat.generate(prompt, system=system)

        if not self._should_deliberate(user_input, arousal):
            return DeliberationResult(draft, "reflex", confidence, refined=False)

        critique = self.chat.generate(
            self._critique_prompt(user_input, draft),
            system=_CRITIC_SYSTEM,
            temperature=0.0,
        )
        if "NO_CHANGES" in critique.upper():
            return DeliberationResult(draft, "deliberated", confidence,
                                      refined=False, critique=critique.strip())

        revised = self.chat.generate(
            self._revise_prompt(prompt, draft, critique), system=system
        )
        return DeliberationResult(revised, "deliberated", confidence,
                                  refined=True, critique=critique.strip())

    def _critique_prompt(self, user_input: str, draft: str) -> str:
        return (
            f'The mind was asked: "{user_input}"\n\n'
            f"Its draft reply:\n\"\"\"\n{draft}\n\"\"\"\n\n"
            "Review the draft against the memories and feeling it was given. "
            "What, if anything, is wrong or unsupported? Reply NO_CHANGES if it's fine."
        )

    def _revise_prompt(self, prompt: str, draft: str, critique: str) -> str:
        return (
            f"{prompt}\n\n"
            f"You drafted this reply:\n\"\"\"\n{draft}\n\"\"\"\n\n"
            f"On reflection, you notice:\n{critique}\n\n"
            "Give your improved final reply, still as yourself. Fix the problems; "
            "don't mention that you revised anything."
        )
