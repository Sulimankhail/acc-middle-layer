"""LOCO step 0 (apps.qualify) against a fake control system: an actuator that
responds, one whose observables never move, one whose setpoint does not read
back, one that does not come back; the timing and the suggested settle values."""
import asyncio
from types import SimpleNamespace

import numpy as np

from acc_middle_layer.apps.qualify import check, summarise
from acc_middle_layer.core.models import Qualification
from dt4acc_lib.model.utils.command import ReadCommand

ORBIT = ReadCommand(id="orbit", property="x")


class FakeCS:
    """orbit = gain * (setpoint - start), updated ``delay`` s after a write, in ``n_updates`` steps"""

    def __init__(self, *, gain=1e-3, delay=0.05, n_updates=1, readback_offset=0.0, stuck=False, hysteresis=0.0):
        self.v = {"S1": 0.0}
        self.gain, self.delay, self.n_updates = gain, delay, n_updates
        self.readback_offset, self.stuck, self.hysteresis = readback_offset, stuck, hysteresis
        self.orbit = np.zeros(4)
        self._task = None

    async def read(self, cmd):
        if cmd.id == "orbit":
            return self.orbit.copy()
        return self.v[cmd.id] + self.readback_offset

    async def _follow(self, target):
        start = self.orbit.copy()
        for k in range(1, self.n_updates + 1):
            await asyncio.sleep(self.delay)
            self.orbit = start + (target - start) * k / self.n_updates

    async def update(self, cmd):
        moved = cmd.value - self.v[cmd.id]
        self.v[cmd.id] = cmd.value
        if self.stuck:
            return
        target = self.gain * self.v[cmd.id] * np.ones(4) + (self.hysteresis if moved < 0 else 0.0)
        self._task = asyncio.ensure_future(self._follow(target))


def run(cs, **kw):
    return asyncio.run(check(cs, "S1", "set_current", 0.1, [ORBIT], stable=0.15, timeout=1.0, poll=0.01, **kw))


def test_ok_with_timing():
    c = run(FakeCS(delay=0.05, n_updates=3))
    assert c.status == "ok" and c.restored
    assert 0.04 < c.response_time < 0.2 and c.settled_time >= c.response_time
    assert len(c.change_times) == 3                           # three updates seen
    assert c.response_max["orbit/x"] == np.float64(1e-4) or abs(c.response_max["orbit/x"] - 1e-4) < 1e-12


def test_failures():
    assert run(FakeCS(stuck=True)).status == "no_response"
    assert run(FakeCS(readback_offset=0.05)).status == "setpoint_mismatch"
    assert run(FakeCS(hysteresis=1e-5)).status == "not_restored"


def test_suggestions_from_update_gaps():
    c = run(FakeCS(delay=0.05, n_updates=3))
    q = summarise(Qualification(facility="fake", control_system="fake", observables=["orbit/x"], stable=0.15,
                                timeout=1.0, poll=0.01, checks=[c]))
    assert q.passed and q.counts == {"ok": 1}
    assert q.max_update_gap is not None and 0.03 < q.max_update_gap < 0.2
    assert q.suggested_stable >= 1.5 * q.max_update_gap - 1e-9
    assert q.suggested_timeout >= 1.5 * c.settled_time - 1e-9
