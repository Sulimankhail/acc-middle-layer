"""In-process twin: the facility's lattice behind dt4acc-lib's PyAT
simulator, device-view commands through the facility's Command Rewriter --
the same path a dt4acc twin takes, without a control system. For tests and
offline studies.

* update(device, property): rewriter.inverse -> lattice element updates;
* read(device, property): the device's value from the lattice (median of
  its lattice properties translated forward, core.device_values); a lattice
  element property is read as is;
* the closed orbit (find_orbit6 at every element) is readable as
  (orbit_device, "orbit_x" / "orbit_y"), named like the Tango twin's ring
  simulator so that facility code is the same;
* ``await settle_supplies()``: every supply written once at the current
  translated from the loaded lattice, as dt4acc's twin does at start-up.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import at
import numpy as np
from dt4acc_lib.bl.command_rewritter import CommandRewriter
from dt4acc_lib.model.utils.command import BehaviourOnError, Command, ReadCommand
from dt4acc_lib.pyat_simulator.accelerator_simulator import PyATAcceleratorSimulator

from ..core.device_values import device_value, devices_with, lattice_ids


class SimControlSystem:
    def __init__(self, ring: at.Lattice, lm, ts, *, orbit_device: str = "orbit",
                 rewriter: Optional[CommandRewriter] = None):
        self.sim = PyATAcceleratorSimulator(at_lattice=ring)
        self.lm, self.ts = lm, ts
        self.rw = rewriter or CommandRewriter(lm, ts)
        self.orbit_device = orbit_device
        self.n_updates = 0

    @property
    def ring(self) -> at.Lattice:
        return self.sim.acc

    def _peek(self, element: str, prop: str) -> float:
        return float(self.sim.get(element).peek(prop))

    async def settle_supplies(self) -> Dict[str, Optional[float]]:
        """Every supply at the current translated from the present lattice,
        written back once (as the twin at start-up); returns the currents."""
        currents = {n: device_value(self.lm, self.ts, self._peek, n, "set_current")
                    for n in devices_with(self.lm, "set_current")}
        for n, i in currents.items():
            if i is not None:
                await self.update(Command(id=n, property="set_current", value=i,
                                          behaviour_on_error=BehaviourOnError.stop))
        return currents

    # --- ControlSystem ------------------------------------------------------------
    async def read(self, cmd: ReadCommand) -> Any:
        if cmd.id == self.orbit_device:
            _, o = at.find_orbit6(self.ring, refpts=range(len(self.ring)))
            return np.asarray(o[:, {"orbit_x": 0, "orbit_y": 2}[cmd.property]])
        if lattice_ids(self.lm, cmd.id, cmd.property):
            return device_value(self.lm, self.ts, self._peek, cmd.id, cmd.property)
        return self._peek(cmd.id, cmd.property)

    async def update(self, cmd: Command) -> None:
        for c in self.rw.inverse(cmd):
            await self.sim.get(c.id).update(c.property, c.value)
        self.n_updates += 1

    async def settle(self, observables: Sequence[ReadCommand], *, stable: float = 0.0, timeout: float = 0.0
                     ) -> Dict[ReadCommand, Any]:
        return {o: await self.read(o) for o in observables}   # computed on demand: always current

    async def close(self) -> None:
        pass

