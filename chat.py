"""Interactive REPL for the brain -- talk to it, watch it remember.

Run:  python chat.py
Needs Ollama running with `llama3.2` and `nomic-embed-text` pulled.

It now has a persistent self: its memories, learned fears, and identity are
saved to ./brain_state on exit and reloaded on the next run, so it is the same
mind each time you come back.

Commands:
  /recall <text>   show what it recalls for <text> (no LLM call)
  /name <name>     rename it
  /whoami          show its current self-model
  /stats           memory statistics
  /audit           toggle grounding audit (fact-checks each reply for made-up
                   memories -- costs one extra model call per turn)
  /quit            save and exit
Anything else is spoken to it. A dim line under each reply shows what was
REALLY in mind (recalled memories, whether emotion fired, mood) vs. what it said.
"""

from brain import Mind, OllamaChat, OllamaEmbedder

STATE_DIR = "brain_state"
DIM = "\033[2m"
YEL = "\033[33m"
RED = "\033[31m"
GRN = "\033[32m"
RESET = "\033[0m"


def _color_verdict(v: str) -> str:
    c = {
        "no-memory-claims": GRN,
        "grounded-reference": GRN,
        "likely-confabulation": RED,
    }.get(v, YEL)
    return f"{c}{v}{RESET}"


def main() -> None:
    print("waking up (loading models)...")
    mind = Mind(
        chat=OllamaChat("llama3.2"),
        embedder=OllamaEmbedder("nomic-embed-text"),
    )
    if mind.load(STATE_DIR):
        print(f"...remembered {len(mind.hippocampus)} things from before.")
    print(f"I'm {mind.identity.name}. Talk to me. /quit to leave, /whoami for who I am.\n")

    audit_mode = False
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            text = "/quit"
        if not text:
            continue
        if text == "/quit":
            print(f"{DIM}saving... (don't force-quit){RESET}")
            try:
                mind.save(STATE_DIR)
                print(f"{DIM}(saved {len(mind.hippocampus)} memories to ./{STATE_DIR}){RESET}")
            except Exception as e:
                # Atomic save means the previous good state survives a failure.
                print(f"{DIM}(save failed: {e}; previous save kept){RESET}")
            break
        if text == "/stats":
            print(mind.hippocampus.stats())
            continue
        if text == "/whoami":
            print(f"{DIM}{mind.identity.render()}{RESET}")
            continue
        if text == "/audit":
            audit_mode = not audit_mode
            print(f"{DIM}(grounding audit {'ON' if audit_mode else 'OFF'}){RESET}")
            continue
        if text.startswith("/name "):
            mind.identity.name = text[6:].strip()
            print(f"{DIM}(okay, I'm {mind.identity.name} now){RESET}")
            continue
        if text.startswith("/recall "):
            for node, score in mind.hippocampus.retrieve(text[8:], k=6, reinforce=False):
                print(f"  {DIM}{score:.3f}  {node.content}{RESET}")
            continue

        result = mind.step(text)
        print(f"{mind.identity.name}> {result.response}")

        # Always-on, deterministic transparency: what was REALLY in mind, and
        # whether the reply talks about a past it didn't actually recall.
        report = mind.check_grounding(result)
        mem_str = "; ".join(m[:35] for m in report.real_memories) or "nothing"
        print(f"{DIM}  [real state] recalled: {mem_str} | emotion: "
              f"{report.affect_fired} | mood: {report.mood:+.2f}{RESET}")
        print(f"{DIM}  [grounding] {_color_verdict(report.verdict)}{DIM} -- "
              f"{report.notes}{RESET}")
        if result.recognition is not None:
            print(f"{DIM}  [recognized] this resembles (sim "
                  f"{result.recognition.similarity:.2f}): "
                  f"{result.recognition.resembles.content[:45]}{RESET}")
        if report.confabulations:
            print(f"{RED}     unsupported 'past' phrases: "
                  f"{', '.join(report.confabulations)}{RESET}")

        if audit_mode:  # optional LLM judge (needs a strong model to be reliable)
            llm = mind.audit(result, text)
            print(f"{DIM}  [llm-judge] {llm.verdict}: {llm.notes}{RESET}")
        print()


if __name__ == "__main__":
    main()
