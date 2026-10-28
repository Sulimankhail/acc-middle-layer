"""In-process twin: the facility's lattice behind dt4acc-lib's PyAT
simulator, device-view commands through the facility's Command Rewriter --
the same path a dt4acc twin takes, without a control system. For tests and
offline studies.

* update(device, property): rewriter.inverse -> lattice element updates;
* read(device, property): the device's value from the lattice (median of
  its lattice properties translated forward, core.device_values); a lattice
  element property is read as is;
* the closed orbit (find_orbit6 at every element) is readable as
  (orbit_device, orbit_properties[plane]), named as the facility's twin
  publishes it, so that facility code is the same; the tunes (phase advance
  over the ring / 2 pi) as (tune_device, tune_properties[plane]);
* ``await settle_supplies()``: every supply written once at the current
  translated from the loaded lattice, as dt4acc's twin does at start-up;
* ``orbit_noise``: optional BPM noise for tests and studies, sigma per
  element and plane ((n_elements, 2), m), added to every orbit read
  (Gaussian, ``noise_seed``); the twins publish a noise free orbit.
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
                 orbit_properties: Optional[Dict[str, str]] = None,
                 tune_device: Optional[str] = None, tune_properties: Optional[Dict[str, str]] = None,
                 rewriter: Optional[CommandRewriter] = None,
                 orbit_noise: Optional[np.ndarray] = None, noise_seed: int = 0):
        self.sim = PyATAcceleratorSimulator(at_lattice=ring)
        self.orbit_noise = None if orbit_noise is None else np.asarray(orbit_noise, float)
        self._rng = np.random.default_rng(noise_seed)
        self.lm, self.ts = lm, ts
        self.rw = rewriter or CommandRewriter(lm, ts)
        self.orbit_device = orbit_device
        props = orbit_properties or {"x": "orbit_x", "y": "orbit_y"}
        self._orbit_column = {props["x"]: 0, props["y"]: 2}
        self.tune_device = tune_device
        tprops = tune_properties or {"x": "x", "y": "y"}
        self._tune_plane = {tprops["x"]: 0, tprops["y"]: 1}
        self.n_updates = 0
        self._orbit_cache = (None, None)        # (n_updates, orbit at every element)
        self._tune_cache = (None, None)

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
        if cmd.id == self.tune_device and cmd.property in self._tune_plane:   # may share the orbit's device
            if self._tune_cache[0] != self.n_updates:
                _, _, el = at.get_optics(self.ring, refpts=[len(self.ring)])
                self._tune_cache = (self.n_updates, el.mu[-1][:2] / (2 * np.pi))
            return float(self._tune_cache[1][self._tune_plane[cmd.property]])
        if cmd.id == self.orbit_device:
            if self._orbit_cache[0] != self.n_updates:   # one closed-orbit solve per lattice state
                _, o = at.find_orbit6(self.ring, refpts=range(len(self.ring)))
                self._orbit_cache = (self.n_updates, o)
            column = self._orbit_column[cmd.property]
            orbit = np.asarray(self._orbit_cache[1][:, column])
            if self.orbit_noise is not None:
                sigma = self.orbit_noise[:, 0 if column == 0 else 1]
                orbit = orbit + sigma * self._rng.standard_normal(orbit.shape)
            return orbit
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

