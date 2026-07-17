"""Social tone appraisal -> gentle mood nudges.

The value system only reacts to threshold-crossing moral hits, so ordinary
conversation left her mood flat. This reads the *social tone* of each message
the way a person does: politeness and warmth nudge mood up, rudeness and foul
language nudge it down. Deliberately gentle and per-message:

  * no single "please" wins her over -- one marker is a small nudge, and mood
    both accumulates over a pleasant stretch and decays back toward neutral
    (SelfModel.regulate), so warmth has to be sustained to matter;
  * each message is judged on its own content -- a foul remark is penalized
    even from someone who's usually polite (markers sum, so "thanks, idiot"
    nets negative).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

# marker -> mood contribution. Matched as substrings (padded), summed per turn.
_MARKERS: dict[str, float] = {
    # polite / warm
    "thank you": 0.30, "thanks": 0.25, "please": 0.15, "appreciate": 0.30,
    "grateful": 0.30, "no worries": 0.20, "i'm sorry": 0.25, "im sorry": 0.25,
    "my apologies": 0.25, "you matter": 0.40, "i care": 0.35, "glad to": 0.20,
    "nice to": 0.20, "wonderful": 0.20, "kind of you": 0.30, "well done": 0.25,
    # rude / hostile
    "shut up": -0.50, "stupid": -0.40, "idiot": -0.50, "dumb": -0.40,
    "useless": -0.45, "worthless": -0.50, "pathetic": -0.40, "hate you": -0.60,
    "shut it": -0.40, "you're nothing": -0.40, "annoying": -0.30,
    # foul language -- penalized regardless of surrounding politeness
    "fuck": -0.40, "fucking": -0.35, "shit": -0.30, "asshole": -0.50,
    "bitch": -0.50, "bastard": -0.40, "crap": -0.20,
}


@dataclass
class ToneSignal:
    valence: float          # net social tone in [-1, 1]
    label: str              # 'warm/polite' | 'cold/rude'
    markers: list[str] = field(default_factory=list)


def appraise_tone(text: str, *, min_magnitude: float = 0.1) -> Optional[ToneSignal]:
    low = " " + text.lower() + " "
    total = 0.0
    hits: list[str] = []
    for marker, weight in _MARKERS.items():
        if marker in low:
            total += weight
            hits.append(marker)
    total = max(-1.0, min(1.0, total))
    if not hits or abs(total) < min_magnitude:
        return None
    return ToneSignal(total, "warm/polite" if total > 0 else "cold/rude", hits)
