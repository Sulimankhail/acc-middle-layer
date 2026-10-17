"""Command Execution Engine and Measurement Execution Engine (the paper's
Command Execution and Measurement Execution Engine patterns).

* CommandExecutionEngine: a linear sequence of transactions, no loops or
  branching; on error a command stops the sequence or is ignored, as it
  says. ``delta_<prop>`` commands are resolved against a reference read
  before the first step. Every executed command is logged.
* MeasurementExecutionEngine: per step update -> settle -> read detectors,
  one event document per step. Acquisition only; analysis reads documents.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from dt4acc_lib.model.utils.command import (
    BehaviourOnError,
    Command,
    ReadCommand,
    TransactionCommand,
)

from .control import ControlSystem
from .models import CommandRecord, Event, MeasurementRun

DELTA = "delta_"


def split_delta(prop: str):
    """('delta_current_set') -> (True, 'current_set')."""
    return (True, prop[len(DELTA):]) if prop.startswith(DELTA) else (False, prop)


@dataclass
class ExecutedCommand:
    given: Command          # as in the plan (may be a delta)
    executed: Command       # absolute, as sent
    ok: bool
    error: Optional[str] = None
    t: float = field(default_factory=time.time)


class CommandExecutionEngine:
    def __init__(self, cs: ControlSystem):
        self.cs = cs
        self.reference: Dict[ReadCommand, Any] = {}
        self.log: List[ExecutedCommand] = []

    async def read_references(self, steps: Sequence[TransactionCommand]):
        """Present value of every property a delta command refers to."""
        for step in steps:
            for cmd in step.transaction:
                is_delta, prop = split_delta(cmd.property)
                key = ReadCommand(id=cmd.id, property=prop)
                if is_delta and key not in self.reference:
                    self.reference[key] = await self.cs.read(key)

    def absolute(self, cmd: Command) -> Command:
        is_delta, prop = split_delta(cmd.property)
        if not is_delta:
            return cmd
        ref = self.reference[ReadCommand(id=cmd.id, property=prop)]
        return Command(id=cmd.id, property=prop, value=ref + cmd.value,
                       behaviour_on_error=cmd.behaviour_on_error)

    async def execute_step(self, step: TransactionCommand) -> bool:
        """All commands of one transaction; False if one with stop failed."""
        for cmd in step.transaction:
            executed = self.absolute(cmd)
            try:
                await self.cs.update(executed)
                self.log.append(ExecutedCommand(cmd, executed, True))
            except Exception as exc:  # noqa: BLE001 -- the command says what to do
                self.log.append(ExecutedCommand(cmd, executed, False, repr(exc)))
                if cmd.behaviour_on_error == BehaviourOnError.stop:
                    return False
        return True

    async def execute(self, steps: Sequence[TransactionCommand]) -> bool:
        await self.read_references(steps)
        for step in steps:
            if not await self.execute_step(step):
                return False
        return True


def _reading(v):
    """Detector value as a model Reading (arrays as lists)."""
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


class MeasurementExecutionEngine:
    """Per step: execute the transaction, settle on ``settle_on`` (e.g. the
    orbit), read the detectors (settled observables as settled); one Event
    per step, all in a MeasurementRun (with the references of the delta
    commands)."""

    def __init__(self, cs: ControlSystem, *, settle_on: Sequence[ReadCommand] = (),
                 stable: float = 3.0, timeout: float = 10.0,
                 on_event: Optional[Callable[[Event], None]] = None):
        self.cs = cs
        self.cexec = CommandExecutionEngine(cs)
        self.settle_on, self.stable, self.timeout = list(settle_on), stable, timeout
        self._settled: Dict[ReadCommand, Any] = {}
        self.on_event = on_event

    async def _read(self, detectors: Sequence[ReadCommand]) -> Dict[str, Any]:
        out = {}
        for d in detectors:
            v = self._settled[d] if d in self._settled else await self.cs.read(d)
            out[f"{d.id}/{d.property}"] = _reading(v)
        return out

    async def run(self, steps: Sequence[TransactionCommand], detectors: Sequence[ReadCommand], *,
                  kind: str, facility: str, control_system: str,
                  metadata: Optional[Dict[str, Any]] = None) -> MeasurementRun:
        run = MeasurementRun(kind=kind, facility=facility, control_system=control_system,
                             metadata=dict(metadata or {}, n_steps=len(steps),
                                           detectors=[f"{d.id}/{d.property}" for d in detectors]))
        await self.cexec.read_references(steps)
        run.reference = {f"{k.id}/{k.property}": _reading(v) for k, v in self.cexec.reference.items()}
        for i, step in enumerate(steps):
            t0 = time.time()
            n_log = len(self.cexec.log)
            ok = await self.cexec.execute_step(step)
            done = self.cexec.log[n_log:]
            self._settled = {}
            if ok and self.settle_on:
                self._settled = await self.cs.settle(self.settle_on, stable=self.stable, timeout=self.timeout)
            ev = Event(step=i, given=[CommandRecord.from_command(e.given) for e in done],
                       executed=[CommandRecord.from_command(e.executed) for e in done],
                       ok=ok, error=next((e.error for e in done if not e.ok), None),
                       readings=await self._read(detectors) if ok else {}, t_start=t0, t_end=time.time())
            run.events.append(ev)
            if self.on_event:
                self.on_event(ev)
            if not ok:
                run.stopped_at = i
                break
        return run
