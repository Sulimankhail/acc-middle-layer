"""Qualify the control system interface before a long measurement (LOCO
review of 9 December 2025, step 0: "configure communication between LOCO and
the machine and qualify that the necessary state transitions can be
successfully completed"; minimise state change time, but data only in steady
state).

Per actuator (device, property, step): read its setpoint, write setpoint +
step, check the setpoint reads back, time how long the observables take to
start changing (response) and to stop changing (settled: unchanged for
``stable`` s), write the old value back and check the observables return.
Every change of the observables is time-stamped, so the gaps between the
updates of the control system (a twin recomputes in steps) show how long
"unchanged" has to last: the Qualification suggests ``stable`` and
``timeout`` for the Measurement Execution Engine.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from dt4acc_lib.model.utils.command import BehaviourOnError, Command, ReadCommand

from ..core.models import ActuatorCheck, Qualification
from ..facility.base import FacilitySetup
from .steerer_response import orbit_observables

OK = "ok"


def _key(o: ReadCommand) -> str:
    return f"{o.id}/{o.property}"


async def _read_all(cs, observables: Sequence[ReadCommand]) -> Dict[str, np.ndarray]:
    return {_key(o): np.atleast_1d(np.asarray(await cs.read(o), float)) for o in observables}


def _changed(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray], atol: float) -> bool:
    return any(a[k].shape != b[k].shape or np.any(np.abs(a[k] - b[k]) > atol) for k in a)


async def _watch(cs, observables, before, *, stable: float, timeout: float, poll: float, atol: float, sleep):
    """(response time, settled time, change times, last values): from now until the
    observables have changed and then stayed for ``stable`` s, or ``timeout``"""
    t0 = time.monotonic()
    last, changes, t_response = before, [], None
    while True:
        await sleep(poll)
        now = time.monotonic() - t0
        values = await _read_all(cs, observables)
        if _changed(values, last, atol):
            changes.append(now)
            t_response = now if t_response is None else t_response
            last = values
        if t_response is not None and now - changes[-1] >= stable:
            return t_response, changes[-1], changes, last
        if now >= timeout:
            return t_response, None, changes, last


async def check(cs, device: str, prop: str, step: float, observables: Sequence[ReadCommand], *, unit: str = "",
                stable: float = 3.0, timeout: float = 30.0, poll: float = 0.1, atol: float = 1e-12,
                setpoint_rtol: float = 1e-6, sleep=None) -> ActuatorCheck:
    import asyncio

    sleep = sleep or asyncio.sleep
    c = ActuatorCheck(device=device, property=prop, step=step, unit=unit, status=OK)
    try:
        v0 = float(await cs.read(ReadCommand(id=device, property=prop)))
    except Exception as exc:  # noqa: BLE001 -- the reason is the result
        c.status, c.detail = "no_readback", f"{type(exc).__name__}: {exc}"
        return c
    c.setpoint_before = v0
    before = await _read_all(cs, observables)
    after = before
    target = v0 + step
    try:
        await cs.update(Command(id=device, property=prop, value=target, behaviour_on_error=BehaviourOnError.stop))
    except Exception as exc:  # noqa: BLE001
        c.status, c.detail = "write_failed", f"{type(exc).__name__}: {exc}"
        return c
    try:
        t_resp, t_settled, changes, after = await _watch(cs, observables, before, stable=stable, timeout=timeout,
                                                         poll=poll, atol=atol, sleep=sleep)
        c.setpoint_read = float(await cs.read(ReadCommand(id=device, property=prop)))
        c.response_time, c.settled_time, c.change_times = t_resp, t_settled, changes
        c.response_max = {k: float(np.max(np.abs(after[k] - before[k]))) if after[k].shape == before[k].shape
                          else float("nan") for k in before}
        if not np.isclose(c.setpoint_read, target, rtol=setpoint_rtol, atol=abs(step) * 1e-6):
            c.status, c.detail = "setpoint_mismatch", f"wrote {target:g}, reads {c.setpoint_read:g}"
        elif t_resp is None:
            c.status, c.detail = "no_response", f"observables unchanged after {timeout:g} s"
        elif t_settled is None:
            c.status, c.detail = "not_settled", f"still changing after {timeout:g} s"
    finally:
        # back to where it was, and the observables with it
        await cs.update(Command(id=device, property=prop, value=v0, behaviour_on_error=BehaviourOnError.stop))
        _, t_back, _, back = await _watch(cs, observables, after, stable=stable, timeout=timeout, poll=poll,
                                          atol=atol, sleep=sleep)
        c.restore_time = t_back
        c.restore_error = {k: float(np.max(np.abs(back[k] - before[k]))) if back[k].shape == before[k].shape
                           else float("nan") for k in before}
        c.restored = all(e <= max(atol, 1e-3 * c.response_max.get(k, 0.0)) for k, e in c.restore_error.items()) \
            if c.response_max else False
        if c.status == OK and not c.restored:
            c.status, c.detail = "not_restored", f"observables off by {c.restore_error} after writing {v0:g} back"
    return c


def actuators(setup: FacilitySetup, ts, *, n_steerers: int = 2, kick: float = 2e-5, rf_step_hz: float = 0.0,
              n_quadrupoles: int = 0, quad_step: float = 1e-3) -> List[Tuple[str, str, float, str]]:
    """(device, property, step, unit): the first n steerers per plane (the step
    for ``kick`` from their conversion), the RF (``rf_step_hz``), the first n
    quadrupole supplies (relative ``quad_step``, given as an absolute step by
    the caller once the current is known: here as a fraction)"""
    from .loco.diagnostics import HZ
    from .steerer_response import steps_for_kick

    out = []
    steps = steps_for_kick(setup, ts, kick)
    for plane in ("x", "y"):
        chosen = [(s, d) for s, d in zip(setup.steerers, steps) if s.plane == plane][:n_steerers]
        out += [(s.supply, setup.supply_property, d, setup.supply_unit) for s, d in chosen]
    if rf_step_hz and setup.rf_device:
        out.append((setup.rf_device, setup.rf_property, rf_step_hz / HZ[setup.rf_unit or "Hz"], setup.rf_unit or ""))
    out += [(q, setup.supply_property, -quad_step, "relative") for q in setup.quadrupole_supplies[:n_quadrupoles]]
    return out


async def qualify(cs, setup: FacilitySetup, ts, *, n_steerers: int = 2, kick: float = 2e-5, rf_step_hz: float = 0.0,
                  n_quadrupoles: int = 0, quad_step: float = 1e-3, stable: float = 3.0, timeout: float = 30.0,
                  poll: float = 0.1, atol: float = 1e-12, log=print) -> Qualification:
    observables = list(orbit_observables(setup))
    if setup.tune_device:
        observables += [ReadCommand(id=setup.tune_device, property=setup.tune_properties[p]) for p in ("x", "y")]
    t_start = time.monotonic()
    checks = []
    for device, prop, step, unit in actuators(setup, ts, n_steerers=n_steerers, kick=kick, rf_step_hz=rf_step_hz,
                                              n_quadrupoles=n_quadrupoles, quad_step=quad_step):
        if unit == "relative":       # quadrupole supplies: a fraction of the present current
            v = float(await cs.read(ReadCommand(id=device, property=prop)))
            step, unit = -step * v, setup.supply_unit
        c = await check(cs, device, prop, step, observables, unit=unit, stable=stable, timeout=timeout, poll=poll,
                        atol=atol)
        log(f"  {device}:{prop} {step:+.3g} {unit}: {c.status}; response {c.response_time}, settled "
            f"{c.settled_time}, restored {c.restored} ({c.restore_time} s){'; ' + c.detail if c.detail else ''}")
        checks.append(c)
    return summarise(Qualification(facility=setup.name, control_system=setup.control_system,
                                   observables=[_key(o) for o in observables], stable=stable, timeout=timeout,
                                   poll=poll, checks=checks, seconds=time.monotonic() - t_start))


def summarise(q: Qualification, margin: float = 1.5) -> Qualification:
    """status counts; suggested stable (margin x the longest gap between two
    updates while settling, at least one poll) and timeout (margin x the
    slowest settling, at least stable)"""
    q.counts = {}
    for c in q.checks:
        q.counts[c.status] = q.counts.get(c.status, 0) + 1
    gaps = [b - a for c in q.checks for a, b in zip(c.change_times, c.change_times[1:])]
    settled = [c.settled_time for c in q.checks if c.settled_time is not None]
    q.max_update_gap = max(gaps) if gaps else None
    q.suggested_stable = max(margin * q.max_update_gap, q.poll) if gaps else None
    if settled:
        q.suggested_timeout = max(margin * max(settled), (q.suggested_stable or q.stable) * 2)
    q.passed = bool(q.checks) and all(c.status == OK for c in q.checks)
    return q
