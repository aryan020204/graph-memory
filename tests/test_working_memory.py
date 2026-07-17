"""Working memory: TTL decay, reinforcement, and cleanup."""

from brain.working_memory import WorkingMemory


class FakeClock:
    """Manually advanced clock so TTL behavior is deterministic in tests."""

    def __init__(self):
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def test_set_get():
    wm = WorkingMemory()
    wm.set("a", 42)
    assert wm.get("a") == 42
    assert wm.get("missing") is None


def test_expiry():
    clock = FakeClock()
    wm = WorkingMemory(default_ttl=10.0, clock=clock)
    wm.set("a", "x")
    clock.advance(9.0)
    assert wm.get("a") == "x"  # still alive
    clock.advance(2.0)
    assert wm.get("a") is None  # expired at t+10


def test_touch_resets_ttl():
    clock = FakeClock()
    wm = WorkingMemory(default_ttl=10.0, clock=clock)
    wm.set("a", "x")
    clock.advance(8.0)
    assert wm.touch("a") is True  # reinforce -> resets to +10
    clock.advance(8.0)
    assert wm.get("a") == "x"  # would have expired without the touch
    assert wm.touch("missing") is False


def test_ttl_reporting():
    clock = FakeClock()
    wm = WorkingMemory(default_ttl=10.0, clock=clock)
    wm.set("a", 1)
    assert wm.ttl("a") == 10.0
    clock.advance(4.0)
    assert wm.ttl("a") == 6.0
    assert wm.ttl("missing") is None


def test_sweep_removes_expired():
    clock = FakeClock()
    wm = WorkingMemory(default_ttl=10.0, clock=clock)
    wm.set("a", 1)
    wm.set("b", 2, ttl=100.0)
    clock.advance(20.0)
    removed = wm.sweep()
    assert removed == 1
    assert "b" in wm
    assert "a" not in wm


def test_len_counts_only_active():
    clock = FakeClock()
    wm = WorkingMemory(default_ttl=10.0, clock=clock)
    wm.set("a", 1)
    wm.set("b", 2, ttl=100.0)
    assert len(wm) == 2
    clock.advance(20.0)
    assert len(wm) == 1
