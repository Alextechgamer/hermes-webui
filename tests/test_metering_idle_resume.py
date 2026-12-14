"""R160: live speed tracking must recover after a long pause (e.g. a tool call).

GlobalMeter.get_stats() used to delete any session idle for more than
_STALE_SECS. The streaming worker registers a stream once, so after a >60 s
tool call every later record_token()/record_reasoning() was silently ignored
and the stream's TTFT was lost for the rest of the turn. Tool events also poll
get_stats(), so the pause alone was enough to trigger the removal.
"""

import api.metering as metering


class _Clock:
    def __init__(self):
        self.wall = 1000.0
        self.mono = 10.0

    def time(self):
        return self.wall

    def monotonic(self):
        return self.mono

    def advance(self, seconds):
        self.wall += seconds
        self.mono += seconds


def _meter(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(metering.time, "time", clock.time)
    monkeypatch.setattr(metering.time, "monotonic", clock.monotonic)
    return metering.GlobalMeter(), clock


def test_speed_and_ttft_survive_a_pause_longer_than_stale_window(monkeypatch):
    m, clock = _meter(monkeypatch)
    m.begin_session("s")
    m.set_pending_started_at("s", clock.wall)

    clock.advance(0.5)
    m.record_token("s", 1)  # first token -> TTFT 500 ms
    for n in range(2, 11):  # 10 deltas over ~0.9 s
        clock.advance(0.1)
        m.record_token("s", n)
    assert m.get_stats("s")["tps_available"] is True
    assert m.get_stats("s")["ttft_ms"] == 500

    # Long tool call: no output for 61 s while tool events poll stats.
    clock.advance(61)
    paused = m.get_stats("s")
    assert paused["tps_available"] is False  # idle streams don't feed the live speed
    assert paused["ttft_ms"] == 500

    # Output resumes: two more deltas.
    m.record_token("s", 11)
    clock.advance(0.5)
    m.record_token("s", 12)

    resumed = m.get_stats("s")
    assert resumed["tps_available"] is True
    # The window restarted at the resumed output: 2 deltas over 0.5 s, not
    # 12 deltas diluted across the 61 s pause.
    assert resumed["tps"] == 4.0
    assert resumed["ttft_ms"] == 500
    assert m.get_ttft_ms("s") == 500


def test_reasoning_after_pause_also_resumes(monkeypatch):
    m, clock = _meter(monkeypatch)
    m.begin_session("s")
    m.record_reasoning("s", 1)
    clock.advance(1.0)
    m.record_reasoning("s", 3)

    clock.advance(61)
    m.get_stats("s")
    m.record_reasoning("s", 4)
    clock.advance(1.0)
    m.record_reasoning("s", 6)

    assert m.get_stats("s")["tps"] == 3.0


def test_idle_stream_does_not_drag_down_active_global_tps(monkeypatch):
    m, clock = _meter(monkeypatch)
    m.begin_session("idle")
    m.record_token("idle", 1)
    clock.advance(1.0)
    m.record_token("idle", 2)  # 2 tok/s, then goes quiet

    clock.advance(61)
    m.begin_session("busy")
    m.record_token("busy", 1)
    clock.advance(1.0)
    m.record_token("busy", 10)

    stats = m.get_stats()
    assert stats["tps"] == 10.0  # only the non-idle stream counts
    assert stats["active"] == 2  # both streams are still open


def test_end_session_still_removes_the_session(monkeypatch):
    m, clock = _meter(monkeypatch)
    m.begin_session("s")
    m.record_token("s", 1)
    clock.advance(61)
    m.get_stats()
    assert "s" in m._sessions
    m.end_session("s", 1)
    assert "s" not in m._sessions
    assert m.get_stats()["active"] == 0
