"""Tune correction: measure the tune response of the facility's tune knobs
(families of quadrupole supplies moved together by a relative step), then
step the knobs until the tunes are at the target.

* measure: per knob, every supply delta -s I0, +s I0, 0 in one transaction
  (Measurement Execution Engine, settled on the tunes) -> TuneResponse;
* correct: k = pinv(M) (target - tunes), I += k I0, read, repeat until
  |target - tunes| < tolerance -> TuneCorrection.

Knobs, supplies and the tune readback come from the FacilitySetup (supplies
from the Liaison Manager); writes go through the control system's device
view, so the same code drives the sim, a twin or the machine.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
from dt4acc_lib.model.utils.command import BehaviourOnError, Command, ReadCommand, TransactionCommand

from ..core.engine import DELTA, MeasurementExecutionEngine
from ..core.models import GroupChange, MeasurementRun, TuneCorrection, TuneIteration, TuneKnob, TuneResponse
from ..facility.base import FacilitySetup

PLANES = ("x", "y")


def tune_observables(setup: FacilitySetup) -> List[ReadCommand]:
    return [ReadCommand(id=setup.tune_device, property=setup.tune_properties[p]) for p in PLANES]


async def read_tunes(cs, setup: FacilitySetup) -> np.ndarray:
    return np.array([float(await cs.read(o)) for o in tune_observables(setup)])


async def knobs(cs, setup: FacilitySetup, names: Optional[Sequence[str]] = None) -> List[TuneKnob]:
    """The setup's tune knobs with every supply's present current as I0."""
    out = []
    for name in names or setup.tune_knobs:
        sup = setup.tune_knobs[name]
        i0 = [float(await cs.read(ReadCommand(id=s, property=setup.supply_property))) for s in sup]
        out.append(TuneKnob(name=name, supplies=sup, property=setup.supply_property, unit=setup.supply_unit,
                            nominal=i0))
    return out


def plan(knobs_: Sequence[TuneKnob], step: float) -> List[TransactionCommand]:
    return [TransactionCommand(transaction=[Command(id=s, property=DELTA + k.property, value=v * i0,
                                                    behaviour_on_error=BehaviourOnError.stop)
                                            for s, i0 in zip(k.supplies, k.nominal)])
            for k in knobs_ for v in (-step, step, 0.0)]


async def measure(cs, setup: FacilitySetup, knobs_: Sequence[TuneKnob], step: float = 1e-3, *,
                  stable: float = 3.0, timeout: float = 10.0) -> MeasurementRun:
    obs = tune_observables(setup)
    engine = MeasurementExecutionEngine(cs, settle_on=obs, stable=stable, timeout=timeout)
    return await engine.run(plan(knobs_, step), obs, kind="tune_response", facility=setup.name,
                            control_system=setup.control_system,
                            metadata=dict(step=step, knobs=[k.model_dump() for k in knobs_]))


def analyse(run: MeasurementRun, setup: FacilitySetup, knobs_: Sequence[TuneKnob], tunes: Sequence[float],
            run_file: Optional[str] = None) -> TuneResponse:
    step = run.metadata["step"]
    keys = [f"{o.id}/{o.property}" for o in tune_observables(setup)]
    q = lambda ev: np.array([float(ev.readings[k]) for k in keys])   # noqa: E731
    cols = []
    for j in range(len(knobs_)):
        minus, plus = run.events[3 * j], run.events[3 * j + 1]
        assert minus.ok and plus.ok, (minus.error, plus.error)
        cols.append((q(plus) - q(minus)) / (2 * step))
    return TuneResponse(facility=setup.name, knobs=list(knobs_), step=step, tunes=list(map(float, tunes)),
                        matrix=np.array(cols).T.tolist(), run=run_file)


async def correct(cs, setup: FacilitySetup, resp: TuneResponse, target: Sequence[float], *,
                  tolerance: float = 1e-4, max_iter: int = 5, rcond: float = 1e-3,
                  response_file: Optional[str] = None) -> TuneCorrection:
    m = resp.matrix_array()
    sv = np.linalg.svd(m, compute_uv=False)
    corr = TuneCorrection(facility=setup.name, response=response_file, target=list(map(float, target)),
                          condition_number=float(sv[0] / sv[-1]), rcond=rcond, tolerance=tolerance)
    tunes = await read_tunes(cs, setup)
    for _ in range(max_iter):
        dq = np.asarray(target) - tunes
        if np.all(np.abs(dq) < tolerance):
            corr.converged = True
            break
        k = np.linalg.pinv(m, rcond=rcond) @ dq
        changes = []
        for knob, kj in zip(resp.knobs, k):
            for s, i0 in zip(knob.supplies, knob.nominal):
                before = float(await cs.read(ReadCommand(id=s, property=knob.property)))
                after = before + kj * i0
                await cs.update(Command(id=s, property=knob.property, value=after,
                                        behaviour_on_error=BehaviourOnError.stop))
                changes.append(GroupChange(device=s, property=knob.property, before=before, after=after,
                                           fitted=float(kj)))
        await cs.settle(tune_observables(setup), stable=3.0, timeout=10.0)
        after = await read_tunes(cs, setup)
        corr.iterations.append(TuneIteration(tunes_before=tunes.tolist(), knob_steps=k.tolist(),
                                             changes=changes, tunes_after=after.tolist()))
        tunes = after
    else:
        corr.converged = bool(np.all(np.abs(np.asarray(target) - tunes) < tolerance))
    return corr
