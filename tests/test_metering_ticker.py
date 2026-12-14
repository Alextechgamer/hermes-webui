"""R262: the periodic metering ticker must keep running for a lone stream.

The streaming worker starts its metering ticker right after
``meter().begin_session(stream_id)``, i.e. before the first token. The old
loop exited as soon as ``get_interval()`` reported idle (10.0), which is
always the case before the first token, so a stream running alone never
received the 1 Hz updates during gaps between output events. The ticker now
keeps polling (cancellably) and only skips emitting while idle.

The driver below replaces ``stop_event.wait`` with a fake that advances a
fake clock, plays scripted output deltas, and reports "stopped" once the
stream closes, so no real time passes.
"""

import api.metering as metering


class _Clock:
    def __init__(self):
        self.wall = 1000.0
        self.mono = 0.0

    def time(self):
        return self.wall

    def monotonic(self):
        return self.mono


class _ScriptedStop:
    """Fake threading.Event: wait(t) advances the clock and runs due actions."""

    def __init__(self, clock, actions, close_at):
        self.clock = clock
        self.actions = sorted(actions, key=lambda a: a[0])
        self.close_at = close_at
        self.waits = []

    def wait(self, timeout):
        self.waits.append(timeout)
        target = self.clock.mono + timeout
        while self.actions and self.actions[0][0] <= target:
            at, action = self.actions.pop(0)
            self.clock.mono = at
            self.clock.wall = 1000.0 + at
            action()
        self.clock.mono = target
        self.clock.wall = 1000.0 + target
        return self.clock.mono >= self.close_at


def _setup(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(metering.time, "time", clock.time)
    monkeypatch.setattr(metering.time, "monotonic", clock.monotonic)
    return metering.GlobalMeter(), clock


def _run(m, clock, actions, close_at):
    stop = _ScriptedStop(clock, actions, close_at)
    emitted = []
    metering.run_metering_ticker(
        stop,
        lambda: m.get_interval() < 10.0,
        lambda: emitted.append((clock.mono, m.get_stats("s"))),
    )
    return stop, emitted


def test_lone_stream_gets_periodic_updates_after_delayed_first_token(monkeypatch):
    m, clock = _setup(monkeypatch)
    m.begin_session("s")  # registered before any output, as in streaming.py

    counter = {"n": 0}

    def delta():
        counter["n"] += 1
        m.record_token("s", counter["n"])

    # First token delayed to t=2.5, a burst, then a 2-second gap with no
    # output events (3.0 -> 5.0), another burst, stream closes at t=8.
    actions = [(2.5, delta), (2.75, delta), (3.0, delta), (5.0, delta), (5.5, delta)]
    stop, emitted = _run(m, clock, actions, close_at=8.0)

    tick_times = [t for t, _ in emitted]
    # Nothing before the first token; then one update per second, including
    # across the gap between output events, until the stream closes.
    assert tick_times == [3.0, 4.0, 5.0, 6.0, 7.0]
    assert all(stats["tps_available"] for _, stats in emitted)
    assert stop.waits and all(w == 1.0 for w in stop.waits)


def test_ticker_emits_nothing_while_idle_and_resumes_after_long_pause(monkeypatch):
    m, clock = _setup(monkeypatch)
    m.begin_session("s")
    actions = [
        (0.5, lambda: m.record_token("s", 1)),
        (0.9, lambda: m.record_token("s", 2)),
        # 70 s pause (a long tool call), then output resumes.
        (70.9, lambda: m.record_token("s", 3)),
        (71.4, lambda: m.record_token("s", 4)),
    ]
    _, emitted = _run(m, clock, actions, close_at=73.0)

    tick_times = [t for t, _ in emitted]
    assert 1.0 in tick_times
    # No idle readings while the stream is quiet beyond the stale window.
    assert not [t for t in tick_times if 61.0 < t < 70.9]
    # Periodic updates resume after the pause, with a live speed reading.
    assert [t for t in tick_times if t > 70.9] == [71.0, 72.0]
    assert emitted[-1][1]["tps_available"] is True


def test_ticker_stops_when_stream_closes_before_any_output(monkeypatch):
    m, clock = _setup(monkeypatch)
    m.begin_session("s")
    stop, emitted = _run(m, clock, [], close_at=3.0)
    assert emitted == []
    assert len(stop.waits) == 3  # returned as soon as the stop event fired
