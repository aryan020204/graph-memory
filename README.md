# brain

A brain-inspired cognitive architecture for LLM agents. It wraps a stateless language model with persistent memory, emotion, values, and self-model — built by deriving each mechanism from what a specific brain structure actually does (hippocampal pattern separation/completion, amygdala fear conditioning, prefrontal deliberation, etc.), rather than bolting on a generic "memory module."

Full design rationale, the neuroscience each piece is grounded in, and a running log of what's implemented vs. deferred: **[ARCHITECTURE.md](ARCHITECTURE.md)**.

## What it actually is

The LLM is stateless — a "language cortex" that generates text and forgets everything between calls. This project is the rest of the mind that wraps it: memory that persists and associates, emotion that colors reasoning, values that resist manipulation, and a self that stays continuous across sessions. Nothing here modifies model weights; the brain and the model are separate substrates joined by text (see `brain/workspace.py`).

**Scope, honestly stated:** this is a synthesis of published ideas (associative/Hebbian memory, Global Workspace Theory, reflection, reinforcement/supervised learning splits from computational neuroscience) into one working, tested system — not a novel mechanism or research contribution. What's less common is the strict neuroscience-fidelity discipline and the built-in instrument for catching the system confabulating about its own memory and feelings (`Mind.check_grounding`) — most memory-augmented agents don't measure whether their own self-reports are true.

## Implemented modules

| Module | File | What it does |
|---|---|---|
| Hippocampus | `hippocampus.py` | Graph + vector long-term memory: threshold/top-k Hebbian links (not all-pairs), decay/forgetting with emotional protection, schema-extraction consolidation, recency+emotion+association-weighted recall, hybrid dense+lexical retrieval, pattern-completion recognition ("this is like before") |
| Working memory | `working_memory.py` | TTL-decaying scratch store — expiry is the forgetting curve |
| Amygdala | `amygdala.py` | Fast pre-reasoning affective triage, one-shot fear conditioning, extinction |
| Values ("the spine") | `values.py` | Weighted values appraised against input; violations/affirmations become felt affect — gives the mind a stance that resists suggestion instead of mirroring whatever it's told |
| Social tone | `tone.py` | Gentle mood response to politeness vs. rudeness, independent of hard value violations |
| Identity / self-model | `identity.py` | Persistent name/traits/values + regulated mood (drifts toward neutral, doesn't get stuck) |
| Prefrontal cortex | `prefrontal.py` | Known/unknown confidence branch + gated Self-Refine (draft → critique → revise), skipped for trivial input |
| Global Workspace | `workspace.py` (`Mind`) | The think-cycle tying everything together: recall → blackboard → salience broadcast → deliberate → write back. Also owns persistence, grounding checks, and grounding-gated revision |
| Embeddings / LLM | `embeddings.py`, `llm.py` | Pluggable `Embedder` and `ChatModel` protocols — Ollama by default, any provider drops in unchanged |

Deferred / not yet built: agency and spontaneous thought (the DMN), basal ganglia, cerebellum, brainstem scheduler, parietal (multimodal). Details and reasoning for each are in `ARCHITECTURE.md`.

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) running locally, with:
  ```
  ollama pull llama3.2
  ollama pull nomic-embed-text
  ```
  Any other model works too — the chat and embedding backends are swappable (`brain/llm.py`).

## Setup

```bash
pip install -e .
pip install pytest   # for the test suite
```

## Run it

```bash
python chat.py
```

Talk to it. It remembers across restarts (saved to `./brain_state`, gitignored — that's personal instance data, not source). Commands: `/whoami`, `/name <name>`, `/recall <text>`, `/stats`, `/audit`, `/quit`.

Every reply is shown with its real internal state — what was actually recalled, whether emotion fired, current mood — and a grounding verdict (`grounded-reference` / `no-memory-claims` / `likely-confabulation`) so you can see when the model is speaking from real memory versus making something up, rather than trusting the prose.

## Tests

```bash
python -m pytest -q
```

75 tests, all deterministic (lexical embedder + mock chat models by default — no Ollama required to run the suite).

## Programmatic use

```python
from brain import Mind, OllamaChat, OllamaEmbedder

mind = Mind(chat=OllamaChat("llama3.2"), embedder=OllamaEmbedder("nomic-embed-text"))
result = mind.step("Hello!")
print(result.response, result.mode, result.confidence)
```
