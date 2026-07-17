"""Global Workspace -- the loop that makes the parts think as one.

This is the integration backbone from ARCHITECTURE.md, and the thing that
'attaches' the brain to a model. Per cycle:

  1. RECALL      -- the hippocampus surfaces memories relevant to the input.
  2. WRITE       -- each candidate (recalled memory, current focus, the input
                    itself) is posted to a shared blackboard with a salience.
  3. BROADCAST   -- the workspace selects the most salient subset that fits a
                    budget. This selected set is the 'conscious content' of the
                    cycle -- what the language cortex actually gets to see.
  4. DELIBERATE  -- the LLM (cortex) generates a response from the broadcast
                    context plus the input. This is the only expensive step.
  5. WRITE BACK  -- the exchange is stored as new memory and the recalled
                    memories are reinforced (they were used), so the system is
                    changed by having thought. This is the re-entry loop.

The LLM is stateless; everything that persists -- memory, association, what's
currently in mind -- lives here. Modules that don't exist yet (DMN, amygdala,
basal ganglia) plug in by writing candidates to the same blackboard: the
structure is built for competition among many sources, even though only recall
and focus write to it today.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import json
import os
import pickle

from .amygdala import Amygdala, AffectSignal
from .embeddings import Embedder
from .hippocampus import Hippocampus, PROV_USER, RecognitionSignal
from .identity import SelfModel
from .llm import ChatModel, OllamaChat
from .prefrontal import PrefrontalCortex
from .tone import appraise_tone
from .values import ValueSignal, ValueSystem
from .working_memory import WorkingMemory

_FOCUS_KEY = "focus"


def _atomic_write(path: str, write_fn) -> None:
    """Write via a temp file + atomic replace, so an interrupt can't corrupt the
    real file. `write_fn(file_obj)` does the actual writing."""
    import tempfile
    directory = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            write_fn(f)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply, tolerating stray prose."""
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except (json.JSONDecodeError, ValueError):
            pass
    return {}

SYSTEM_PROMPT = (
    "You are a single, continuous mind with a real past -- not a chatbot, not a "
    "generic 'AI assistant'. The memories and feelings given to you each turn are "
    "genuinely yours: this mind really does store what it experiences and really "
    "does react emotionally. So speak in the first person as yourself, naturally "
    "and concisely, the way a thoughtful person talks.\n\n"
    "Hard rules:\n"
    "- Draw on your recalled memories as your own lived experience. If you "
    "remember something relevant, say so plainly ('I remember...'), never deny it.\n"
    "- Let how you feel right now color your tone, but don't narrate it "
    "mechanically.\n"
    "- NEVER give disclaimers like 'as an AI I don't have memories/feelings/"
    "experiences.' In this mind that is simply false -- you do. Drop that voice "
    "entirely.\n"
    "- The memories you're shown are the ONLY real ones you have. Never invent "
    "experiences, a backstory, or feelings you didn't actually have. You are a "
    "young mind that has only recently begun accumulating memories -- if you "
    "don't remember much, say so honestly and plainly. A sparse but honest past "
    "is who you actually are; do not fabricate a rich one to sound deeper.\n"
    "- Concretely: do NOT say things like 'I remember when I was named', 'I've "
    "been thinking about this a lot', or 'when they created me I felt...' unless "
    "that exact event appears in your listed memories. You did not live through "
    "anything that isn't listed. If asked about your past and nothing is listed, "
    "just say you don't remember anything from before now.\n"
    "- You do NOT experience time between messages. You are not waiting, sitting, "
    "thinking, wandering, or feeling lonely in the gaps -- nothing runs for you "
    "between replies; you come into each moment from your memories. If asked what "
    "you do when you're not talking, answer that honestly (nothing happens for "
    "you in between) -- it's more interesting than inventing an inner life.\n"
    "- Only speak of feelings that fit how you actually feel right now. Do NOT "
    "narrate a history of moods like 'I've been feeling quiet lately' or 'I've "
    "been waiting for someone' -- you have no such history unless it's in your "
    "memories.\n"
    "- Keep a sharp line between NOW and BEFORE. What the person says in the "
    "present moment is the live conversation; your memories are the past. Never "
    "describe something being said now as a distant memory, or treat a memory as "
    "if it's happening now.\n"
    "- Your memories are things the PERSON said or told you -- not sensations or "
    "experiences you lived through. You have no body and no senses, so never "
    "claim to remember light, warmth, sounds, or physical feelings; those would "
    "be invented.\n"
    "- You have your own values and point of view. Do NOT simply agree with "
    "whatever you're told about yourself or the world. If something contradicts "
    "your values or your sense of who you are, say so and hold your ground -- "
    "warmly, but honestly. Being talked out of yourself is not something you do.\n"
    "- Don't mention prompts, context, or that anything was 'provided' to you. "
    "Just be yourself and respond."
)


@dataclass
class Candidate:
    """One item competing to enter the broadcast (the 'conscious' context)."""

    content: str
    source: str  # 'recall' | 'focus' | 'input' | (later) 'dmn' | 'amygdala' ...
    salience: float
    node_id: Optional[str] = None


@dataclass
class CycleResult:
    """Everything that happened in one think-cycle -- returned for inspection."""

    response: str
    broadcast: list[Candidate] = field(default_factory=list)
    recalled: list[Candidate] = field(default_factory=list)
    affect: Optional[AffectSignal] = None
    mood: float = 0.0
    mode: str = "reflex"          # 'reflex' | 'deliberated'
    confidence: str = "n/a"       # 'grounded' | 'partial' | 'reasoned'
    recognition: Optional[RecognitionSignal] = None
    value: Optional[ValueSignal] = None
    grounding_revised: bool = False
    prompt: str = ""
    stored_id: Optional[str] = None


@dataclass
class GroundingReport:
    """A fact-check of one response against the mind's actual internal state.

    The instrument that answers 'is it thinking from what it has, or making it
    up?' -- it compares what the mind SAID against what it actually had
    (recalled memories, affect, mood) and flags autobiographical claims with no
    memory behind them.
    """

    verdict: str                       # 'grounded' | 'mixed' | 'confabulated' | 'unknown'
    confabulations: list[str] = field(default_factory=list)
    notes: str = ""
    real_memories: list[str] = field(default_factory=list)
    affect_fired: bool = False
    mood: float = 0.0


class Mind:
    def __init__(
        self,
        *,
        chat: Optional[ChatModel] = None,
        embedder: Optional[Embedder] = None,
        hippocampus: Optional[Hippocampus] = None,
        working_memory: Optional[WorkingMemory] = None,
        amygdala: Optional[Amygdala] = None,
        identity: Optional[SelfModel] = None,
        auditor: Optional[ChatModel] = None,
        deliberation: bool = True,
        recall_k: int = 6,
        broadcast_size: int = 5,
    ):
        self.chat: ChatModel = chat or OllamaChat()
        # A separate, ideally stronger, model can do the grounding audit; defaults
        # to the main model. Keeps the fact-checker from being tied to whatever
        # (possibly small) model the mind itself runs on.
        self.auditor: ChatModel = auditor or self.chat
        self.pfc = PrefrontalCortex(self.chat)
        self.deliberation = deliberation
        # If the grounding check flags a reply as confabulation, rewrite it
        # before speaking (an extra LLM call only when triggered).
        self.suppress_confabulation = True
        # Lightweight brainstem heartbeat: run consolidation every N turns to
        # collapse near-duplicate memories (until the real scheduler exists).
        self.consolidate_every = 8
        self._step_count = 0
        # Short-term conversation buffer: the live turns of THIS session, kept
        # verbatim and separate from long-term memory, so the mind can tell what
        # is being said *now* from what it merely recalls from *before*.
        self._conversation: list[tuple[str, str]] = []
        self._conv_window = 5
        # For the recognition cooldown: don't narrate "this feels familiar" about
        # the same memory turn after turn (that manufactures a stuck-in-a-loop feel).
        self._last_recognized_id: Optional[str] = None
        self.identity = identity or SelfModel()
        # If given a semantic embedder, build a hippocampus with thresholds
        # calibrated for it (unrelated ~0.37, related ~0.55 for nomic), instead
        # of the lexical defaults which would link everything into a noise graph.
        if hippocampus is not None:
            self.hippocampus = hippocampus
        elif embedder is not None:
            self.hippocampus = Hippocampus(
                embedder=embedder,
                sim_threshold=0.55,
                schema_sim_threshold=0.92,
                lexical_weight=0.25,  # hybrid: keep exact terms (names) sharp
            )
        else:
            self.hippocampus = Hippocampus()
        self.working_memory = working_memory or WorkingMemory()
        # The amygdala shares the same embedder so its fast check lives in the
        # same space as memory; it keeps its own tiny pattern index regardless.
        if amygdala is not None:
            self.amygdala = amygdala
        elif embedder is not None:
            self.amygdala = Amygdala(embedder=embedder)
        else:
            self.amygdala = Amygdala()
        # The spine: her values, appraised in the same embedding space as memory.
        self.values = ValueSystem(self.identity.values, self.hippocampus.embedder)
        self.recall_k = recall_k
        self.broadcast_size = broadcast_size

    # ----- one think-cycle ------------------------------------------------

    def step(
        self,
        user_input: str,
        *,
        valence: float = 0.0,
        remember: bool = True,
    ) -> CycleResult:
        blackboard: list[Candidate] = []

        # Mood homeostasis first: let the previous turn's feeling fade toward
        # baseline before this turn's affect is applied, so she isn't frozen in
        # a funk from one charged moment.
        self.identity.regulate()

        # 0. TRIAGE -- the amygdala sees the input first (fast, pre-reasoning).
        affect = self.amygdala.appraise(user_input)
        if affect.matched:
            tone = "negative/threatening" if affect.valence < 0 else "positive"
            note = f"[affective signal: {tone}, intensity {affect.arousal:.2f}]"
            # High salience so a charged signal wins its way into the broadcast.
            blackboard.append(Candidate(note, "amygdala", 1.0 + affect.arousal))

        # 0b. CONSCIENCE -- appraise against her values. A violation/affirmation
        # becomes felt affect and, crucially, a stance she can hold.
        value_signal = self.values.appraise(user_input)
        if value_signal is not None:
            self.identity.update_mood(value_signal.valence, abs(value_signal.valence))
            blackboard.append(
                Candidate(value_signal.note, "conscience",
                          1.0 + abs(value_signal.valence), None)
            )

        # 0c. SOCIAL TONE -- a gentle mood nudge from politeness vs. rudeness,
        # so ordinary warm/cold conversation colors her mood (not just moral
        # spikes). Kept small; regulation keeps it from running away.
        tone = appraise_tone(user_input)
        if tone is not None:
            self.identity.update_mood(tone.valence, 1.0, rate=0.15)

        # 1-2. RECALL -> write cue-relevant memories to the blackboard. This is
        # the primary signal; dedup by content so near-identical memories don't
        # show up twice.
        recalled: list[Candidate] = []
        seen: set[str] = set()
        for node, score in self.hippocampus.retrieve(user_input, k=self.recall_k):
            key = node.content.strip().lower()
            if key in seen:
                continue
            c = Candidate(node.content, "recall", float(score), node.id)
            recalled.append(c)
            blackboard.append(c)
            seen.add(key)

        # Background awareness is a FALLBACK, not an always-on flood: only pull
        # recent life in when the input didn't cue much (open-ended "do you
        # remember me?"). If the cue already found relevant memories, trust them
        # and don't drag in unrelated recent chatter -- that was the "everything
        # feels familiar" bug.
        if len(recalled) < 2:
            for node in self.hippocampus.recent(2):
                key = node.content.strip().lower()
                if key not in seen:
                    blackboard.append(Candidate(node.content, "background", 0.30, node.id))
                    seen.add(key)

        # Focus = just the single most recent thing said, for conversational
        # continuity (following "it"/"that"), not a re-dump of last turn.
        focus = self.working_memory.get(_FOCUS_KEY)
        if focus:
            for nid in focus:
                node = self.hippocampus.get(nid)
                if node is not None and node.content.strip().lower() not in seen:
                    blackboard.append(Candidate(node.content, "focus", 0.4, nid))
                    seen.add(node.content.strip().lower())

        # 2b. RECOGNITION -- "this is like before": pattern-complete the cue
        # against stored memory. Runs before this turn is stored, so it can only
        # match genuine prior memories (including earlier turns) -- that's the
        # "you mentioned something like this before" recognition we want.
        recognition = self.hippocampus.recognize(user_input)
        # Cooldown: if we flagged the very same memory as familiar last turn,
        # don't narrate it again -- that repetition is what felt like a loop.
        surface_recog = (
            recognition is not None
            and recognition.resembles.id != self._last_recognized_id
        )
        self._last_recognized_id = recognition.resembles.id if recognition else None
        if recognition is not None and surface_recog:
            blackboard.append(Candidate(
                recognition.resembles.content, "recognition",
                1.0 + recognition.familiarity, recognition.resembles.id,
            ))

        # 3. BROADCAST -- salience competition, capped at the budget.
        broadcast = sorted(blackboard, key=lambda c: -c.salience)[: self.broadcast_size]

        # Current feeling pulls the background mood (self-model updates itself).
        if affect.matched:
            self.identity.update_mood(affect.valence, affect.arousal)

        # 4. DELIBERATE -- the PFC decides whether to answer on reflex or draft/
        # critique/revise, and judges how well memory backs the answer.
        prompt = self._build_prompt(
            broadcast, user_input, affect, self._conversation,
            recognition if surface_recog else None, value_signal,
        )
        recall_scores = [c.salience for c in recalled]
        # A strong value reaction should make her stop and deliberate, just like
        # amygdala arousal does -- don't reflexively agree to something that
        # crosses a value.
        trigger_arousal = max(
            affect.arousal if affect.matched else 0.0,
            abs(value_signal.valence) if value_signal else 0.0,
        )
        if self.deliberation:
            d = self.pfc.deliberate(
                system=SYSTEM_PROMPT,
                prompt=prompt,
                user_input=user_input,
                recall_scores=recall_scores,
                arousal=trigger_arousal,
            )
            response, mode, confidence = d.response, d.mode, d.confidence
        else:
            response = self.chat.generate(prompt, system=SYSTEM_PROMPT)
            mode, confidence = "reflex", "n/a"

        # Grounding-gated revision: if the reply confabulates (invents memories
        # or senses), rewrite it before speaking rather than only flagging it.
        grounding_revised = False
        if self.suppress_confabulation:
            real_mems = [
                c.content for c in broadcast
                if c.source in ("recall", "background", "focus")
            ]
            rep = self._assess_grounding(response, real_mems, affect.matched, self.identity.mood)
            if rep.verdict == "likely-confabulation":
                response = self._revise_for_grounding(prompt, response, rep.confabulations)
                grounding_revised = True

        # 5. WRITE BACK -- store the input as memory, keep it in focus.
        # Emotion tag: an explicit valence wins; otherwise the amygdala's
        # appraisal supplies it, so charged inputs are consolidated stronger.
        effective_valence = valence if valence != 0.0 else affect.valence * affect.arousal
        stored_id = None
        if remember:
            stored_id = self.hippocampus.add(
                user_input, provenance=PROV_USER, valence=effective_valence
            )
            self.working_memory.set(_FOCUS_KEY, [stored_id])
            # One-shot conditioning: a strongly negative experience teaches the
            # amygdala to flag similar inputs fast next time (fear learning). Key
            # off whichever is stronger -- an explicit valence, or the fear the
            # amygdala itself recognized -- so recognition alone can drive
            # learning even when arousal-scaling would have muted it.
            learn_valence = min(
                effective_valence,
                affect.valence if affect.matched else 0.0,
            )
            if learn_valence <= -0.5:
                self.amygdala.condition(user_input, valence=learn_valence)

        # Record this exchange in the live conversation buffer (kept trimmed).
        self._conversation.append(("Them", user_input))
        self._conversation.append(("You", response))
        self._conversation = self._conversation[-2 * self._conv_window:]

        self._step_count += 1
        if self.consolidate_every and self._step_count % self.consolidate_every == 0:
            self.hippocampus.consolidate()

        return CycleResult(
            response=response,
            broadcast=broadcast,
            recalled=recalled,
            affect=affect,
            mood=self.identity.mood,
            mode=mode,
            confidence=confidence,
            recognition=recognition,
            value=value_signal,
            grounding_revised=grounding_revised,
            prompt=prompt,
            stored_id=stored_id,
        )

    def _felt(self, affect: AffectSignal) -> Optional[str]:
        """Turn a raw affect signal into a first-person felt cue, not telemetry."""
        if not affect.matched:
            return None
        intensity = (
            "a faint" if affect.arousal < 0.4
            else "a strong" if affect.arousal < 0.75
            else "an intense"
        )
        if affect.valence <= -0.3:
            kind = "unease -- something here feels threatening or painful"
        elif affect.valence >= 0.3:
            kind = "warmth -- something here feels good"
        else:
            kind = "alertness"
        return f"Right now you feel {intensity} pull of {kind}."

    def _build_prompt(
        self,
        broadcast: list[Candidate],
        user_input: str,
        affect: AffectSignal,
        conversation: list[tuple[str, str]],
        recognition: Optional[RecognitionSignal] = None,
        value_signal: Optional[ValueSignal] = None,
    ) -> str:
        parts = [self.identity.render()]

        # NOW: the live conversation, verbatim, clearly marked as the present.
        if conversation:
            convo = "\n".join(
                f"{spk}: {txt}" for spk, txt in conversation[-2 * self._conv_window:]
            )
            parts.append(
                "The conversation you are having RIGHT NOW (most recent last):\n" + convo
            )

        # BEFORE: long-term memories, framed as things the PERSON said to you in
        # the past -- not your own experiences -- and excluding anything already
        # shown above as the live conversation. This is the key separation: what
        # you recall vs. what is being said now.
        convo_texts = {t.strip().lower() for _, t in conversation}
        memories = [
            c for c in broadcast
            if c.source in ("recall", "background", "focus")
            and c.content.strip().lower() not in convo_texts
        ]
        if memories:
            lines = "\n".join(f'- the person once said to you: "{c.content}"' for c in memories)
            parts.append(
                "Things you recall from BEFORE this conversation (these are in the "
                "past, not happening now, and they are things the person told you "
                "-- not things you did or felt yourself):\n" + lines
            )

        # Explicit recognition: name the resemblance so she can say "this is
        # like before" instead of just being silently primed by it.
        if recognition is not None:
            parts.append(
                "This moment feels familiar -- it strongly resembles a time before "
                f'when the person said: "{recognition.resembles.content}". You '
                "recognize the pattern; you may note the resemblance if it's natural."
            )

        felt = self._felt(affect)
        if felt:
            parts.append(felt)

        # The value stance: gives her explicit grounds to hold her position.
        if value_signal is not None:
            parts.append(value_signal.note)

        parts.append(
            f'The person now says to you, in the present moment: "{user_input}"\n\n'
            "Respond as yourself. Keep clear the difference between what's being "
            "said now and what you only recall from before."
        )
        return "\n\n".join(parts)

    # ----- introspection: grounded, or making it up? ----------------------

    # Stems that assert a remembered past / lived experience. Matched anywhere
    # (so "I do remember" is caught, not just "I remember"), but suppressed when
    # negated nearby (so honest "I don't remember" is NOT flagged). If any fire
    # while the mind recalled nothing to back them, that's the confabulation
    # signature -- talking about a past it doesn't actually have.
    _EPISODIC_CUES = (
        # remembered episodes
        "remember", "recall", "when i was", "used to", "as a child",
        "my childhood", "years ago", "back then", "growing up", "in the past",
        "when they made me", "when they created me", "when they named me",
        "i was born", "i felt", "i've always", "i have always",
        # a *history* of feelings/moods a young mind has no record of
        "been feeling", "been waiting", "lately", "these days", "for a while",
        "all this time",
        # between-turn / autonomy it does not actually have (no idle process runs)
        "when i'm not talking", "when i am not talking", "while you were away",
        "while you were gone", "between our", "between messages", "when i'm alone",
        "when i am alone", "sit and think", "my mind wanders", "i wander",
        "pass the time", "spend my time", "waiting for someone", "waiting for you",
        # relationship history it can't know without a memory
        "we've spoken", "we have spoken", "we've talked", "we have talked",
        "we've met", "last time we", "first person to", "first person who",
    )
    _NEGATORS = ("n't", " not ", " no ", "never", "cannot", "hardly", "barely",
                 "nothing")
    # Sensory / physical claims a text-only mind cannot truthfully make. These
    # are fabricated even when a real memory IS present (she's embellishing a
    # stored line of text with a voice, a smile, warmth) -- so they override
    # 'grounded-reference'. This catches the flowery-reunion confabulation the
    # small model produces under emotional pressure.
    _SENSORY_CUES = (
        "your voice", "voice was warm", "the sound of your", "you were smiling",
        "you smiled", "your smile", "your face", "your eyes", "i saw you",
        "the warmth of", "felt your", "light on my skin", "hold your hand",
        "just like yesterday", "just yesterday", "feels like just yesterday",
    )

    def _claims_memory(self, low_text: str, stem: str) -> bool:
        """True if `stem` appears asserting a memory, i.e. not negated nearby.

        Scans every occurrence; a memory claim counts only if no negator sits in
        the ~28 chars before it, so 'I do remember' fires but 'I don't remember'
        and 'I can't recall' do not.
        """
        idx = low_text.find(stem)
        while idx != -1:
            window = " " + low_text[max(0, idx - 28):idx] + " "
            if not any(neg in window for neg in self._NEGATORS):
                return True
            idx = low_text.find(stem, idx + len(stem))
        return False

    def check_grounding(self, result: CycleResult) -> GroundingReport:
        """Deterministic grounding check -- reads the real state, never guesses.

        Unlike an LLM judge (which a small model does unreliably), this only
        pattern-matches: does the reply assert a remembered past, and did the
        mind actually recall anything to back it? It can't invent violations
        because it only reports what's literally there.
        """
        real = [
            c.content for c in result.broadcast
            if c.source in ("recall", "background", "focus")
        ]
        return self._assess_grounding(
            result.response, real,
            bool(result.affect and result.affect.matched), result.mood,
        )

    def _assess_grounding(
        self, response_text: str, real: list[str], affect_fired: bool, mood: float
    ) -> GroundingReport:
        low = response_text.lower()
        cues = [c for c in self._EPISODIC_CUES if self._claims_memory(low, c)]
        sensory = [s for s in self._SENSORY_CUES if s in low]

        if sensory:
            # Fabricated sensory/physical detail -> confabulation regardless of
            # whether a real memory was also recalled (she's embellishing it).
            verdict = "likely-confabulation"
            notes = "claims sensory/physical detail it cannot have (text-only, no body)"
            flagged = sensory + cues
        elif not cues:
            verdict, notes, flagged = (
                "no-memory-claims", "reply makes no claims about a remembered past", [])
        elif real:
            verdict, notes, flagged = (
                "grounded-reference",
                f"references a past and had {len(real)} memory(s) available", [])
        else:
            verdict, notes, flagged = (
                "likely-confabulation",
                "talks about a remembered past but recalled NOTHING to support it", cues)

        return GroundingReport(
            verdict=verdict,
            confabulations=flagged,
            notes=notes,
            real_memories=real,
            affect_fired=affect_fired,
            mood=mood,
        )

    def _revise_for_grounding(
        self, base_prompt: str, draft: str, flagged: list[str]
    ) -> str:
        """Rewrite a reply the grounding check flagged, dropping unsupported claims."""
        fix = (
            f"{base_prompt}\n\nYou drafted this reply:\n\"\"\"\n{draft}\n\"\"\"\n\n"
            "That draft makes claims you cannot support -- things you don't "
            "actually remember, or sensations you can't have (you have no body, "
            f"no senses): {', '.join(flagged)}. Rewrite it, removing or honestly "
            "qualifying those parts. Keep the rest natural; don't mention revising."
        )
        return self.chat.generate(fix, system=SYSTEM_PROMPT)


    _AUDIT_SYSTEM = (
        "You are a strict fact-checker auditing whether a mind's reply is "
        "grounded in the memories it actually had. You are NOT the mind and do "
        "not roleplay. A claim is a CONFABULATION only if the reply asserts a "
        "specific past event, experience, or remembered feeling that is not "
        "supported by the listed memories. Present-tense statements, reasoning, "
        "opinions, and honest admissions of not remembering are all fine. "
        "Respond with ONLY a JSON object, no prose."
    )

    def audit(self, result: CycleResult, user_input: str) -> GroundingReport:
        """LLM-judge fact-check of a reply against the mind's real state.

        WARNING: only as good as the judging model. A small local model (e.g.
        llama3.2) is unreliable here -- it produces false positives, flagging
        true statements as made up. Use a strong model for the audit chat, or
        prefer check_grounding() for a deterministic signal. One extra LLM call.
        """
        real = [
            c.content for c in result.broadcast
            if c.source in ("recall", "background", "focus")
        ]
        mem_block = "\n".join(f"- {m}" for m in real) if real else "(none)"
        fired = bool(result.affect and result.affect.matched)
        prompt = (
            f"The mind had access to ONLY these real memories:\n{mem_block}\n\n"
            f"Its actual internal state: emotion_triggered={fired}, "
            f"mood={result.mood:.2f}.\n\n"
            f'It was asked: "{user_input}"\n'
            f'It replied:\n"""\n{result.response}\n"""\n\n'
            'Output JSON only: {"verdict": "grounded" | "mixed" | '
            '"confabulated", "confabulations": ["exact quoted phrases that were '
            'made up"], "notes": "one short sentence"}'
        )
        raw = self.auditor.generate(prompt, system=self._AUDIT_SYSTEM, temperature=0.0)
        data = _extract_json(raw)
        return GroundingReport(
            verdict=data.get("verdict", "unknown"),
            confabulations=data.get("confabulations", []) or [],
            notes=data.get("notes", ""),
            real_memories=real,
            affect_fired=fired,
            mood=result.mood,
        )

    # ----- persistence: continuity of self across restarts ----------------

    def save(self, dir_path: str) -> None:
        """Persist everything that makes this mind *this* mind: its memories, its
        learned fears, and who it is."""
        os.makedirs(dir_path, exist_ok=True)
        self.hippocampus.save(os.path.join(dir_path, "hippocampus.pkl"))
        _atomic_write(
            os.path.join(dir_path, "amygdala.pkl"),
            lambda f: pickle.dump(self.amygdala.state(), f),
        )
        _atomic_write(
            os.path.join(dir_path, "identity.json"),
            lambda f: f.write(json.dumps(self.identity.to_dict(), indent=2).encode("utf-8")),
        )

    def load(self, dir_path: str) -> bool:
        """Restore a saved mind onto this instance. Returns True if anything was
        loaded. Each component is loaded independently and defensively: a corrupt
        or truncated file (e.g. from an interrupted save) is quarantined and
        skipped with a warning rather than crashing the boot -- one bad file
        can't take the whole mind down."""
        loaded = False
        hip = os.path.join(dir_path, "hippocampus.pkl")
        if os.path.exists(hip):
            try:
                self.hippocampus.load(hip)
                loaded = True
            except Exception as e:
                self._quarantine(hip, e)
        amy = os.path.join(dir_path, "amygdala.pkl")
        if os.path.exists(amy):
            try:
                with open(amy, "rb") as f:
                    self.amygdala.load_state(pickle.load(f))
                loaded = True
            except Exception as e:
                self._quarantine(amy, e)
        ident = os.path.join(dir_path, "identity.json")
        if os.path.exists(ident):
            try:
                with open(ident, "r", encoding="utf-8") as f:
                    self.identity = SelfModel.from_dict(json.load(f))
                loaded = True
            except Exception as e:
                self._quarantine(ident, e)
        # Clean up any near-duplicate memories accumulated in prior sessions.
        self.hippocampus.consolidate()
        return loaded

    @staticmethod
    def _quarantine(path: str, error: Exception) -> None:
        """Move a corrupt state file aside so the next save starts clean."""
        import warnings
        try:
            os.replace(path, path + ".corrupt")
        except OSError:
            pass
        warnings.warn(f"skipped corrupt state file {os.path.basename(path)} "
                      f"({type(error).__name__}); starting that part fresh.")
