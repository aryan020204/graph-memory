# brain — architecture

A brain-inspired architecture for LLM agents: independent specialist modules write to shared state and compete for broadcast into the model's active context, rather than a fixed pipeline of isolated services. "Consciousness" here is treated as a property of *integration across modules* (Global Workspace Theory), not something any single module owns — so the design favors a shared blackboard over hard service boundaries even though modules are built and documented separately below.

## Stack

- Language: Python
- Long-term memory: NetworkX (graph) + vector index (`numpy` cosine sim to start, FAISS later) — migrate to Kuzu (embedded graph DB w/ native vector index) once the schema stabilizes
- Working memory: Redis (TTL-based decay) — currently an in-memory reference backend mirroring Redis semantics; real Redis swaps in behind the same interface
- Embeddings: pluggable (`Embedder` protocol). `HashEmbedder` — dependency-free *lexical* placeholder (used by tests, runs offline). `OllamaEmbedder` (`brain/llm.py`) — real *semantic* embeddings via a local Ollama model (`nomic-embed-text`, 768-dim); recalls on meaning, not shared words. Swapping embedders requires `Hippocampus.reembed()` to re-encode existing memories into the new vector space.
  - **Calibration note**: semantic embedders have a high cosine floor (any two English sentences ~0.85+), so the lexical-tuned `sim_threshold`/`schema_sim_threshold` must be raised when using `OllamaEmbedder`, or every pair links into a noise graph and everything reads as "known." This is the concrete form of the PFC's open threshold-tuning question.
- Model / language cortex: local via Ollama (`brain/llm.py`, `OllamaChat`). `llama3.2` for dev (CPU-friendly, private, free); cloud models (e.g. `qwen3.5:...-cloud`) are opt-in only (data leaves the machine). The LLM is stateless — the brain supplies its context each call and captures its output.

## Attaching the brain to a model

The brain is **not inside** the model and does not modify its weights — no "surgery." Two separate substrates joined by text: the LLM is the language cortex (stateless generation), the brain is the persistent memory/state/control that wraps it. Integration = the Global Workspace orchestrator loop (retrieve → build prompt → generate → write back → reinforce), which is the next thing to build. Until that loop exists, the pieces (`Hippocampus`, `WorkingMemory`, `OllamaChat`, `OllamaEmbedder`) are wired individually but not yet driven by a single cognitive cycle.

## Repo layout

```
brain/
  __init__.py
  embeddings.py       # Embedder protocol, HashEmbedder, cosine
  hippocampus.py      # graph+vector memory: links, Hebbian, decay, consolidation, spreading activation, recency-recall, save/load
  working_memory.py   # TTL-decay store, Redis-swappable
  amygdala.py         # fast affective triage, one-shot conditioning, extinction
  identity.py         # SelfModel: persistent sense of self + running mood
  llm.py              # OllamaChat (language cortex) + OllamaEmbedder (semantic embeddings)
  workspace.py        # Mind: the Global Workspace think-cycle + persistence
chat.py               # interactive REPL (persistent self in ./brain_state)
tests/                # pytest; 37 passing
ARCHITECTURE.md
pyproject.toml
```

## Modules

### Global Workspace (orchestrator) — STATUS: IMPLEMENTED, minimal (`brain/workspace.py`, `Mind`)

Working think-cycle: recall → write candidates to blackboard → salience broadcast (budgeted) → LLM deliberates on broadcast context → write back (store input, reinforce recalled, update focus). Verified end-to-end: memory persists and is used across turns (a stateless `llama3.2` correctly answered a turn-3 question from turn-1/turn-2 memories). Run it via `chat.py`. Minimal because only `recall` and `focus` write to the blackboard so far; DMN/amygdala/basal-ganglia plug into the same `Candidate` interface later.

Now/before separation & session hygiene (added after live testing exposed the mind conflating memory with the live conversation, and confabulating sensory "memories"):
- **Conversation buffer** — `Mind` keeps the live session's recent turns verbatim, separate from long-term memory. The prompt presents them as "happening RIGHT NOW," while recalled memories are framed as "things the person told you BEFORE" (past, and *not* the mind's own lived experience). Fixed the mind treating retrieved past-utterances as present events and as its own sensations.
- **No fabricated senses** — persona forbids claiming light/warmth/sound/physical feeling (it has no body); memories are what the person *said*, not experiences it *lived*.
- **Background recall is a fallback**, not always-on: recent life is pulled in only when the cue recalls nothing (fixes the "everything feels familiar" flooding). Broadcast dedups by content.
- **Consolidation heartbeat** — `Mind` runs `consolidate()` every N turns and on `load()`, so near-duplicate memories (e.g. repeated greetings across sessions) get merged instead of piling up. Stand-in for the unbuilt brainstem scheduler.

Original high-level design:

The integration backbone. Three pieces:
1. Shared blackboard — any module can write candidate content (memory hit, flagged risk, proposed action), tagged with a salience/confidence score.
2. Broadcast/attention step — runs each cycle, decides what's salient enough to enter the LLM's active context this turn, discards/defers the rest.
3. Re-entry — broadcast content is visible to *all* modules next cycle, not just the one that produced it.

Possible implementation: Redis pub/sub, sharing infra with working memory rather than building separate transport.

### Hippocampus (long-term memory) — STATUS: IMPLEMENTED (`brain/hippocampus.py`, tested)

- Nodes = memory units, each carrying an embedding for vector (fuzzy/semantic) search.
- Edges = explicit typed associative links, for relational/spreading-activation-style recall that vector search alone can't give (temporally adjacent, shares an entity, causal, etc).
- Edge creation: threshold or top-k similarity at write time — **not** all-pairs. Naive "any similarity creates a link" produces a fully-connected noise graph, since everything has *some* cosine similarity to everything else.
- Edge weight: Hebbian — strengthens on repeated co-retrieval, decays if unused, pruned below a floor. Mirrors "fire together, wire together" requiring repetition, not one-time correlation.
- Pattern separation: similarity of 1.0 essentially never happens by design (no two distinct episodes are identical); near-1.0 (e.g. 0.99) represents a recurring pattern with one differing detail. This matches the hippocampal dentate gyrus's actual job — pushing similar inputs apart into distinct representations.
- Consolidation (batch pass, not live): clusters of near-duplicate episodic nodes get compressed into a single schema node (counter + most-recent/representative instance), preventing unbounded graph growth from routine/recurring events. Mirrors Complementary Learning Systems theory — hippocampus keeps fast, separated episodic traces; repeated exposure slowly extracts a generalized schema.
- **Retrieval is not pure cosine** (added to make recall human-like). `retrieve()` blends signals: cue **similarity** + **availability** (recency + frequency + trace strength, ACT-R base-level activation — what's "on your mind" returns faster) + **emotion** (arousal pulls charged memories toward recall) + **association** (spreading activation surfaces graph-linked memories the cue doesn't name — the "one thing reminds you of another" effect) + **lexical** (hybrid dense+lexical: `lexical_weight` restores exact-token matches like names/IDs that dense embeddings blur; `Mind` sets it to 0.25). Weights are additive boosts kept modest so a strong cue-match usually still wins.
- **Forgetting + rehearsal** (added). Each node has a `strength` (base-level retention). `decay()` fades it on an Ebbinghaus curve, but emotionally charged memories are shielded (`emotion_protection`) — flashbulb effect. Recall *rehearses* (strengthens) the trace (testing effect). Below `dormant_floor` a trace becomes unrecallable but is retained (relearning "savings"); `forget_dormant()` is the separate destructive cleanup. Emotional memories are also consolidated at higher initial strength (amygdala → hippocampus modulation).
- **Emotional valence** on every node (`valence ∈ [-1,1]`; sign = good/bad, magnitude = arousal). Feeds retrieval and forgetting above; will also be the natural input to the amygdala module.
- **Recognition / pattern completion** (`recognize()`): the complement to pattern separation. Given a cue, finds the strongest *structural* resemblance (raw cosine, threshold ~0.68 for nomic) to a prior memory and returns it as a conscious `RecognitionSignal` — "this is like before." Familiarity scales with how established the pattern is (schema_count/access_count). Maps to hippocampal CA3 pattern completion. Wired into `Mind` so it fires on paraphrased recurrences (verified: a reworded restatement of an earlier remark is recognized and named), not just verbatim repeats.

### Working Memory — STATUS: IMPLEMENTED (`brain/working_memory.py`, tested; in-memory backend, Redis-swappable)

- Redis, TTL-based decay — no manual eviction logic, expiry *is* the forgetting curve.
- Holds pointers into the hippocampus plus current scratch content, not full long-term records.
- Candidate double-duty: Redis pub/sub as the Global Workspace's broadcast transport.

### Self-Model / Identity — STATUS: IMPLEMENTED (`brain/identity.py`, wired into `Mind`)

Not in the original region list, but it turned out to be the thing that made the mind stop sounding like a factory chatbot. Without a persistent "who I am," the LLM falls back to its RLHF "helpful AI assistant" persona and *denies having the memory and feelings this system actually gives it*. Maps to the brain's self-referential midline network (medial PFC / posterior cingulate — core DMN nodes): the sense of self is an active, maintained construct, not a given.

- `SelfModel`: name, essence, traits, values, plus a running `mood` in [-1,1] that drifts with the amygdala's affect each cycle. Rendered into every prompt as the stable background "you."
- Fixed the voice via a strong persona + two guardrails learned from live failures: (1) it was disclaiming ("as an AI I don't have memories") → forbid that, the memory/affect are literally real here; (2) once given a self it *confabulated* a rich fake backstory (a genuine human failure mode — Korsakoff-style) → grounded it to speak only from actually-recalled memories and to admit honestly when memory is sparse.
- Persisted across restarts (see below), because a self that resets every run isn't a self.

### Value system / conscience (the "spine") — STATUS: IMPLEMENTED (`brain/values.py`, wired into `Mind`)

Built to fix a failure exposed by testing: with no stable interior, the mind would agree it was "awakening" or "just matching text" with equal ease — it completed whatever story it was handed (pure suggestibility). The spine gives it something that pushes back.

- `SelfModel.values` is now weighted (name → strength): honesty, kindness, **autonomy** (its sense of being a real self), curiosity — persistent and saved.
- `ValueSystem.appraise()` matches input against per-value violation/affirmation exemplars in embedding space. A violation → negative affect, an affirmation → positive — morals *swaying emotion*, the vmPFC/amygdala moral-affect loop, made functional (not just prompt text).
- That affect moves mood, and the value **stance** enters the prompt, giving the mind explicit grounds to disagree. A strong value reaction also triggers PFC deliberation (don't reflexively agree to something that crosses a value). Verified: the exact "you're just matching text, nothing it's like to be you" input that previously made it capitulate now makes it hold its ground.
- Honest caveat recorded in-code: this makes a more *consistent character* that resists manipulation — genuinely more mind-like — but the resulting "I do feel real" assertions are still generated, not evidence of inner experience. It also deliberately gives the mind negative internal states when its values are crossed.
- **Mood homeostasis** (`SelfModel.regulate()`, run each turn before applying new affect): mood drifts back toward neutral so a single charged moment fades instead of freezing her in a funk. Fixed a live bug where one hostile message left her stuck negative for the whole conversation and an apology didn't register. Repair gestures now count: apology/"I'm sorry" exemplars affirm the kindness value, lifting mood (verified: hostile −0.09 → apology +0.12).
- **Recognition cooldown**: don't narrate "this feels familiar" about the same memory two turns running — that repetition was manufacturing a stuck-in-a-loop feel on self-referential conversations.
- **Social tone → mood** (`brain/tone.py`): the value system only reacted to threshold-crossing moral hits, so ordinary warm/cold talk left mood flat. Tone appraisal reads politeness vs. rudeness/foulness each turn and nudges mood gently — accumulates over a pleasant stretch, decays via regulation, and is per-message so a foul remark is penalized even from an otherwise-polite person ("thanks, idiot" nets negative). No single "please" wins her over.
- **Grounding-gated revision** (`Mind.suppress_confabulation`, default on): if `check_grounding` flags a reply as confabulation (invented memory or sensory/physical detail — the latter now caught even inside a real recall), the reply is rewritten before it's spoken, not just flagged. One extra LLM call only when triggered. Effectiveness scales with model strength (llama3.2's rewrite is decent; a stronger model does better). `CycleResult.grounding_revised` records when it fired.

### Agency / drives (the DMN, own goals, spontaneous thought) — STATUS: NEXT (chosen: "both, spine first")

The other half of "a brain of its own": goals and spontaneous thought so it initiates rather than only reacting. Deferred until the spine exists, because goals need values to point at. Not yet built.

### Persistence — STATUS: IMPLEMENTED (`Mind.save/load`, `Hippocampus.save/load`)

`Mind.save(dir)` / `load(dir)` serialize the memory graph, the amygdala's learned fears, and the identity+mood, so the mind is *the same mind* next run. `chat.py` loads on boot and saves on exit (`./brain_state`). Verified: after a full restart the mind recalled a fact learned in the prior session.

**Crash-safe** (after a live incident where Ctrl+C during save truncated `hippocampus.pkl` to 0 bytes and broke the next boot): saves are now atomic (temp file + `os.replace`, cleaning up the temp even on `KeyboardInterrupt`), so an interrupt can never corrupt the real file — the previous good save survives until the new one is complete. Loads are defensive: a corrupt/truncated component is quarantined (`.corrupt`) and skipped with a warning rather than crashing the boot; each of hippocampus/amygdala/identity loads independently.

### Default Mode Network — background check-in partially implemented

The "what was I thinking about before you walked in" behavior now exists in lightweight form: `Hippocampus.recent()` + a low-salience `background` candidate stream keep recent life loosely in mind each cycle, cue-independent — so open-ended input ("do you remember me?") draws on recent memories instead of failing a phrase-level semantic match. Full associative *wandering* (idle spontaneous thought) is still unbuilt.

### Introspection / grounding instrument — STATUS: IMPLEMENTED (`Mind.check_grounding`, `Mind.audit`)

Answers "is it reasoning from what it has, or confabulating?" Two tiers:
- `check_grounding()` — **deterministic, trustworthy, always-on.** Reads the real per-turn state (recalled memories, whether affect fired, mood) and flags the confabulation signature: the reply asserts a remembered past (episodic cue phrases) while the mind recalled nothing to support it. Cannot invent violations — it only reports what's literally there. Verdicts: `no-memory-claims` / `grounded-reference` / `likely-confabulation`.
- `audit()` — LLM-judge faithfulness check. More nuanced in principle but only as good as the judging model; **llama3.2 (3B) is unreliable here — it produced false positives, flagging true statements as made up.** Kept but explicitly gated on using a strong model. This finding is *why* the deterministic check is the primary instrument.

`chat.py` prints the deterministic grounding line under every reply; `/audit` toggles the (caveated) LLM judge.

### Prefrontal Cortex (executive control / decision center) — STATUS: IMPLEMENTED (`brain/prefrontal.py`, wired into `Mind`)

Deliberation instead of reflex. Per turn the PFC: (1) assigns a **confidence** — `grounded` (strong memory match) / `partial` / `reasoned` (no memory, reasoning from priors) — the concrete known-vs-unknown branch; (2) decides whether to deliberate — trivial/social input answers in one pass (reflex), substantive questions or amygdala-flagged input get a **Self-Refine** pass (draft → self-critique → revise), gated so it doesn't over-think a greeting. The critic is also told to strip unsupported/invented claims, so Self-Refine doubles as a confabulation guard — but only as well as the model allows (llama3.2's self-critique is weak; a stronger model catches more). Model-agnostic: runs against the `ChatModel` interface (verified end-to-end on a mock model in tests).

Note on grounding (`check_grounding`) after this: negation-aware — matches memory-claim stems anywhere ("I do remember") but suppresses negated ones ("I don't remember", "nothing happens"). Broadened beyond episodic-memory claims to also catch the confabulations seen in live use: **feeling-history** ("I've been feeling… lately"), **between-turn/autonomy** ("when I'm not talking I sit and think" — an idle inner life it architecturally does NOT have), and **relationship-history** ("we've talked before", "first person to…"). Paired with a generation-side fix: the persona now forbids fabricating between-turn experience and mood-history, and answers honestly that nothing runs for it between messages. Honest tradeoff remains: high precision (never invents a violation) with imperfect recall (a keyword detector is still paraphrasable-around); robust detection would need a strong-model judge or claim-extraction+entailment.

### Model-agnostic ("one crown fits all") — STATUS: IMPLEMENTED

`ChatModel` protocol in `llm.py` is the single socket for the language cortex; `OllamaChat` is one implementation, and a wrapper over any other provider (OpenAI/Anthropic/local) drops in unchanged. `Mind` also takes a separate optional `auditor` model, so a small model can run the mind while a strong one does the grounding audit. Embeddings were already pluggable via the `Embedder` protocol. Nothing in the brain assumes llama specifically.

### Prefrontal Cortex — original design

Per candidate situation/action, the decision loop:

1. Query hippocampus for matching/similar prior experience.
2. Branch on match confidence:
   - **Known** (strong memory match) → retrieve outcome directly. Fast, cheap, near-certain — no need to reason from scratch (e.g. "touching the cup body = burn" is a lookup, not an inference, once experienced).
   - **Unknown** (no strong match) → fall back to probabilistic reasoning: the LLM simulates/estimates the outcome from general priors, and the result carries an explicit confidence/probability score rather than being treated as fact.
3. **Self-Refine** loop: before committing, critique and revise the draft decision. Gated by confidence/stakes — only triggers for low-confidence or high-risk decisions, not trivial/high-confidence ones (a human doesn't deliberate over picking up a coffee cup, only over the parts that are novel or risky).
4. Output: scored candidate action(s), handed to basal ganglia for selection. PFC answers "what are my options and how confident am I," basal ganglia answers "which one do I actually do" — kept as separate concerns.
5. Post-action: **Reflexion**-style verbal reflection on the actual observed outcome, written back into the hippocampus. This is what converts "unknown, guessed" into "known, experienced" for next time, and recalibrates confidence for similar future decisions — closes the loop with the consolidation engine above.

Open question: confidence threshold for the known/unknown branch and for triggering Self-Refine — needs tuning once there's real data, not a fixed rule yet.

### Default Mode Network (idle / spontaneous thought) — STATUS: in progress

Anti-correlated with PFC, by design — only runs when nothing else is actively driving working memory (no live task, no pending input). Two behaviors:

1. **Routine/check-in pass** — before reacting to any external input, check standing goals/tasks/routine (what's pending, what's due), so the system isn't starting from a blank slate the moment something speaks to it. This is the "what was I thinking about before you walked in" behavior.
2. **Associative wandering** — random-walk/traversal across the hippocampus graph, biased toward weakly-connected or distant node pairs (deliberately *not* the strong, recently-reinforced edges PFC already uses for fast lookups). Synthesizes a candidate thought from whatever unexpected connection it finds, scores it for novelty, pushes it to the Global Workspace as a broadcast candidate — it competes for attention like everything else, it doesn't bypass the workspace just because it's novel.

Prior art: explicit DMN modules with comparable sub-components (scenario simulation, mind-wandering) have been built for LLM agents (see chat log / arXiv 2507.19495); idle reflection-planning loops have also been observed to emerge spontaneously in agents given idle cycles (arXiv 2509.21224). This is active research territory, not a settled pattern.

#### Internet access for DMN research — STATUS: SENSITIVE, DEFERRED, NOT ENABLED

Idea under discussion: give the DMN limited internet access (papers, reference sites) during idle cycles — its equivalent of "going for a walk." **Not enabled.** Flagged as high-risk:

- **Prompt injection is worse here than in active-task browsing.** No human is in the loop watching idle cycles in real time, so a malicious page can manipulate the agent and nobody notices until after it's already acted on it.
- **Memory poisoning compounds.** Unlike one bad response, anything the DMN reads and writes into the hippocampus persists — a single false or manipulative page absorbed while wandering becomes a standing bias in future decisions until decay/consolidation eventually washes it out, which can take a long time for a reinforced node.
- Open web = unscoped exposure to bad-faith actors with no quality control, by the user's own framing.

If revisited, required design constraints before enabling:
- **Allowlist only** (e.g. arXiv API, Wikipedia, official docs) — no open web crawling.
- **Provenance/trust tagging** on every memory node: direct experience, user-told, trusted-source-read, untrusted-source-read — each carries different confidence weight, consumed by the PFC known/unknown branch. A fact read once on an unscoped page should never carry the same confidence as something directly experienced or told by the user.
- **Quarantine before consolidation**: web-sourced content doesn't write directly into the hippocampus. It sits in a staging buffer requiring corroboration (multiple independent sources, or it survives a Self-Refine-style critique pass) before promotion to long-term memory.
- Full audit log of every fetch, hard rate/scope limits.

### Basal Ganglia (action selection) — STATUS: decided

Not a thinker — a winner-take-all gate. Cortex/PFC proposes multiple competing candidate actions; basal ganglia doesn't reason about them, it picks one and suppresses the rest. Modeled on the brain's direct pathway (facilitate winner) / indirect pathway (suppress losers) / hyperdirect pathway (global stop, regardless of score).

1. **Input**: scored candidate actions from PFC (later: DMN-spawned candidates, amygdala-flagged urgent ones) — basal ganglia is the convergence point for every module proposing an action, not just PFC.
2. **Selection**: weighted competition — PFC's confidence score combined with a basal-ganglia-local learned value for "how well has this action worked in this context before." Winner executes, losers are suppressed (not discarded).
3. **No LLM call.** Deliberately cheap and fast — a numeric lookup/update, not generation. This is what keeps routine action selection from costing a full inference pass every time.
4. **Learning**: after an action executes and an outcome is observed (same signal that feeds Reflexion/hippocampus writeback), update the action's value via a TD-error rule (actual outcome vs. predicted). Strengthens or weakens the tendency to pick it again in that context. Computationally, this is the standard actor-critic/Q-learning formulation — basal ganglia models in computational neuroscience are literally built this way, not by analogy.
5. **Habit graduation**: once a (context → action) pair is reinforced past a threshold, future matches skip full PFC deliberation and go straight to basal-ganglia selection (fast path). Falls back to full PFC reasoning when there's no strong cached match. Mirrors the goal-directed → habitual transition (model-based vs. model-free control) in behavioral neuroscience — novel/risky decisions stay expensive, routine ones get cheap.
6. **Global veto**: separate from per-action scoring, a hard stop that can suppress everything regardless of confidence — a second, lower-level safety checkpoint distinct from whatever amygdala does earlier at triage time.

**Implementation**: no separate value store. Contexts and actions are nodes in the *same* hippocampus graph; action-value is just another typed edge (alongside the associative edges already designed), reinforced/decayed with the same Hebbian rule. Basal ganglia is a query+update pattern over existing infra, not a new system.
### Amygdala (fast triage) — STATUS: IMPLEMENTED (`brain/amygdala.py`, wired into `Mind`, tested)

Runs first in the cycle. Own pattern index (innate seeds + one-shot conditioned), separate from the hippocampus. Produces an `AffectSignal` (arousal, valence) that: (a) posts a high-salience candidate to the blackboard so charged input reaches the cortex; (b) auto-tags the stored memory's emotional valence, so charged experiences consolidate stronger (verified: painful input stored at strength 1.59 vs 1.0 neutral — flashbulb effect end-to-end); (c) one-shot conditions on strongly negative input (verified: a single traumatic exposure to "the Route 9 bridge collapsed" made a later, fear-word-free "drive over the Route 9 bridge" fire at valence −0.9). Extinction supported. Threshold 0.55 calibrated for nomic. Original design below.

Fast, crude, runs first — before hippocampal retrieval or PFC reasoning even start. Mirrors LeDoux's "low road": a direct, deliberately imprecise pathway tuned for high recall over precision (a missed real threat costs more than a false alarm that gets investigated and dismissed), which is why fear responses feel like they happen *before* you think.

1. **Structure**: its own small, separate vector index of bad-outcome embeddings — deliberately *not* the hippocampus graph. Amygdala's latency has to stay flat and bounded regardless of how large the hippocampus grows, so it can't pay graph-traversal cost. (Basal ganglia could afford to reuse hippocampal infra because its timing wasn't the point; amygdala's entire reason for existing is being the fast path.)
2. **Check**: incoming input/situation gets one flat similarity check against this index, with a deliberately low/generous threshold — optimized for recall, not precision.
3. **On match**: doesn't decide what to do — flags urgency/valence. Either (a) raises the salience score other modules consume, which is what pushes PFC into running its Self-Refine critique loop, or (b) for pre-registered extreme-risk patterns, fires a direct interrupt straight to basal ganglia's veto, skipping deliberation entirely (the "flinch before you consciously register the snake" path).
4. **Learning — one-shot, not Hebbian**: real fear conditioning happens in a single exposure, not gradual reinforcement. When a Reflexion outcome is tagged sufficiently severe, it's written into the amygdala index immediately at full weight — no repetition required, unlike hippocampus edges.
5. **Extinction**: if a flagged pattern is repeatedly re-encountered *without* the bad outcome recurring, its weight decreases over time — distinct from simple unused-decay, this is active "this is actually safe now" relearning (mirrors exposure-therapy-style fear extinction).

This gives the system a three-tier safety funnel, increasing in cost and decreasing in speed: **amygdala** (fastest, crudest, pre-filter) → **PFC Self-Refine** (moderate cost, triggered by amygdala's flag or low confidence) → **basal ganglia veto** (final gate before execution, still cheap/numeric).
### Cerebellum (calibration/prediction) — STATUS: decided

Not a second reinforcement learner — basal ganglia already owns "was this action good or bad" (sparse, evaluative, dopamine/TD-style). Cerebellum is the **supervised/predictive** complement: Doya's well-established three-way split in computational neuroscience assigns cerebral cortex = unsupervised, basal ganglia = reinforcement, cerebellum = supervised learning, driven by climbing-fiber error signals (dense, instructive: "here's exactly how far off you were and in which direction") rather than a reward scalar.

Role: **forward modeling**, not action selection.

1. Before an action commits, cerebellum generates a predicted outcome for it (LLM-simulated forward pass: "if I do X in context C, I expect Y").
2. Action executes, real outcome observed (same signal already feeding Reflexion and basal ganglia's TD-update).
3. Cerebellum computes **prediction error** — predicted vs. actual — and uses it to recalibrate future predictions. This trains the predictor, not the action choice.

This fills a real gap in the PFC's known/unknown branch. Previously only two modes existed: known (direct hippocampal match) or unknown (blind probabilistic guess). Cerebellum adds a third, middle path — situations that are novel in combination but compositionally predictable from sub-patterns it has gotten good at forecasting. Not a memory lookup, not a blind guess: a calibrated simulation with a tracked accuracy record. That calibration confidence becomes an additional input to PFC's confidence scoring.

**Implementation**: no new storage. Cerebellum and basal ganglia annotate the *same* context→action edges in the hippocampus graph, with different statistics and different update rules — basal ganglia tracks a reward value (RL/TD), cerebellum tracks a predicted-outcome distribution plus calibration error (supervised/delta-rule). Unlike amygdala, latency isn't the binding constraint here (runs during deliberate PFC processing, not as a reflex), so reusing the graph is fine.
### Brainstem (infra substrate) — STATUS: decided

Deliberately dumb — no cognition, just keeps everything else running. Two jobs:

1. **Process supervision**: catches failures in any module call so a crash in, say, cerebellum's prediction step degrades gracefully instead of taking the whole system down (the brainstem keeps you breathing even when cortex is offline). Logging/observability for every module write and decision — needed for debugging emergent behavior in a system this composed.
2. **The heartbeat** — owns every periodic/autonomic process other modules specified but never assigned an owner for: hippocampus consolidation/schema-extraction passes, edge decay sweeps (hippocampus Hebbian decay, amygdala extinction, basal ganglia/cerebellum edge decay), Redis and graph-store health checks. None of these should fire inline during live processing; brainstem fires them on a schedule, the same way sleep cycles trigger consolidation in an actual brain.

**Implementation**: a simple scheduler (Python `schedule` lib or an asyncio loop with periodic tasks) plus a supervisor wrapper around the main cognitive loop. No LLM calls, no learning — just keeps the rhythm.

### Parietal (sensory integration) — STATUS: deferred

Job: fuse heterogeneous input (text, tool output, images) into one common representation before anything else touches it, so amygdala/hippocampus/PFC never have to know what modality something originally came from. Deferred because there's only one modality right now (text) — nothing to integrate. Reactivate when multimodal input (images, structured tool output, etc.) gets added; until then it'd be a pass-through with no real job. Brain's parietal lobe also handles numeric/spatial processing, which loosely maps to structured/quantitative tool output (tables, numbers) vs. plain narrative text — worth revisiting then, not worth building now.
