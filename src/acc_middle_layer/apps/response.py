"""Generic actuator response: step each actuator -step, +step and back,
settle and read the observables after each step (Measurement Execution
Engine), and take central differences.

The smallest building block: steerer response (orbit), RF response
(dispersion), quadrupole response (tunes, BBA) are this with different
actuators and observables.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from dt4acc_lib.model.utils.command import BehaviourOnError, Command, ReadCommand, TransactionCommand

from ..core.engine import DELTA, MeasurementExecutionEngine
from ..core.models import MeasurementRun


@dataclass(frozen=True)
class Actuator:
    device: str
    property: str
    step: float


def plan(actuators: Sequence[Actuator]) -> List[TransactionCommand]:
    """Per actuator: delta -step, +step, 0 (back to its reference)."""
    return [TransactionCommand(transaction=[Command(id=a.device, property=DELTA + a.property, value=v,
                                                    behaviour_on_error=BehaviourOnError.stop)])
            for a in actuators for v in (-a.step, a.step, 0.0)]


async def measure(cs, actuators: Sequence[Actuator], observables: Sequence[ReadCommand], *,
                  kind: str, facility: str, control_system: str, stable: float = 3.0, timeout: float = 10.0,
                  metadata: Optional[Dict[str, Any]] = None) -> MeasurementRun:
    engine = MeasurementExecutionEngine(cs, settle_on=observables, stable=stable, timeout=timeout)
    return await engine.run(plan(actuators), observables, kind=kind, facility=facility,
                            control_system=control_system,
                            metadata=dict(metadata or {}, actuators=[a.__dict__ for a in actuators]))


def central_differences(run: MeasurementRun, extract: Callable[[Dict[str, Any]], np.ndarray]):
    """(actuator ids, half steps, columns): column j = (obs(+) - obs(-)) /
    (setpoint(+) - setpoint(-)) of actuator j, from the executed setpoints."""
    ids, half, cols = [], [], []
    for k in range(0, len(run.events) - 1, 3):
        minus, plus = run.events[k], run.events[k + 1]
        (cm,), (cp,) = minus.executed, plus.executed
        assert cm.id == cp.id and cm.property == cp.property, (cm, cp)
        d = cp.value - cm.value
        ids.append(cm.id); half.append(d / 2)
        cols.append((extract(plus.readings) - extract(minus.readings)) / d)
    return ids, half, cols
