"""Persistence: a saved mind reloads as the same mind (memories, fears, self)."""

from brain import Amygdala, Hippocampus, HashEmbedder, Mind, SelfModel


def test_hippocampus_save_load_roundtrip(tmp_path):
    h = Hippocampus(embedder=HashEmbedder())
    a = h.add("coffee is hot", valence=-0.5)
    h.add("coffee is very hot")
    path = str(tmp_path / "hip.pkl")
    h.save(path)

    h2 = Hippocampus(embedder=HashEmbedder())
    n = h2.load(path)
    assert n == 2
    assert h2.get(a).content == "coffee is hot"
    assert h2.get(a).valence == -0.5
    # Recall still works on the restored graph.
    assert h2.retrieve("hot coffee", k=2)


def test_identity_roundtrip():
    s = SelfModel(name="Nova", mood=-0.3)
    s2 = SelfModel.from_dict(s.to_dict())
    assert s2.name == "Nova"
    assert abs(s2.mood + 0.3) < 1e-9


def test_amygdala_state_roundtrip():
    a = Amygdala(HashEmbedder(), seed_innate=False)
    a.condition("snake bite venom", valence=-0.9)
    saved = a.state()
    b = Amygdala(HashEmbedder(), seed_innate=False)
    b.load_state(saved)
    assert len(b) == 1
    assert b.appraise("snake venom nearby").matched


def test_mind_save_load(tmp_path):
    # Uses the lexical embedder so no Ollama is required in tests.
    mind = Mind(embedder=HashEmbedder())
    mind.identity.name = "Echo"
    mind.hippocampus.add("my name is Aryan", valence=0.0)
    mind.amygdala.condition("falling from heights", valence=-0.9)
    d = str(tmp_path / "state")
    mind.save(d)

    fresh = Mind(embedder=HashEmbedder())
    assert fresh.load(d) is True
    assert fresh.identity.name == "Echo"
    assert len(fresh.hippocampus) == 1
    assert fresh.hippocampus.retrieve("my name is", k=3)
    assert len(fresh.amygdala) >= 1


def test_load_missing_returns_false(tmp_path):
    mind = Mind(embedder=HashEmbedder())
    assert mind.load(str(tmp_path / "nonexistent")) is False
