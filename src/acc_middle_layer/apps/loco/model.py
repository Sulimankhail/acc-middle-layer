"""LOCO stage 2: the response model.

* OrmModel: linear 6D closed-orbit response at fixed RF of thin steerers at
  the BPMs, from one ``find_m66`` (path length and dispersion included);
* GroupModel: the facility's lattice as an in-process twin
  (control.sim.SimControlSystem): supplies settled at their nominal
  currents, parameter groups (supplies, magnets, skew supplies; see
  groups.py) applied through the Liaison Manager and Translation Service --
  what the twin does, so a twin measurement is reproduced to the
  linearisation floor. Steerer columns are per unit of the supply (A): kick
  per A from each supply's own conversion over the measurement's +-step.
"""
from __future__ import annotations

import asyncio
import copy
from typing import Callable, Sequence

import at
import numpy as np
from dt4acc_lib.model.utils.command import BehaviourOnError, Command, ReadCommand

from ...control.sim import SimControlSystem
from ...core.models import OpticsAtBpms, OrbitResponse, ParameterGroup
from .groups import with_nominal
from ...facility.base import FacilitySetup


class OrmModel:
    """Linear 6D closed-orbit response at fixed RF of thin steerers, at BPMs.

    For a kick e right after steerer element j (at a = j + 1), the closed
    orbit there is z_a = (1 - M_a)^-1 e, with M_a the one-turn matrix at a;
    at a BPM i it is T(a -> i) z_a. A 6D lattice (cavity on) gives the
    fixed-RF response, i.e. including the path-length (dispersion) term.
    Everything from one ``find_m66`` call.
    """

    def __init__(self, ring_fn: Callable[[], at.Lattice], steerer_index: Sequence[int],
                 steerer_plane: Sequence[int], steerer_factor: Sequence[float], bpm_index: Sequence[int],
                 steerer_length: Sequence[float] = ()):
        self.ring_fn = ring_fn
        self.j = np.asarray(steerer_index)
        self.plane = np.asarray(steerer_plane)        # 0: x' kick, 1: y' kick
        self.factor = np.asarray(steerer_factor)      # KickAngle per unit of the device value
        self.bpm = np.asarray(bpm_index)
        # a kick spread over an element of length L (host magnet's dipole
        # term) leaves the element with offset theta L / 2 as well
        self.length = np.asarray(steerer_length, float) if len(steerer_length) else np.zeros(len(self.j))

    def orm(self, with_dispersion: bool = False, df_hz: float = 1.0) -> np.ndarray:
        ring = self.ring_fn()
        a = self.j + 1
        refs = np.unique(np.concatenate([a, self.bpm]))
        m0, ms = at.find_m66(ring, refpts=refs)
        T = {int(r): m for r, m in zip(refs, ms)}
        eye = np.eye(6)
        cols = []
        for aj, pl, f, length in zip(a, self.plane, self.factor, self.length):
            ta = T[int(aj)]
            ta_inv = np.linalg.inv(ta)
            ma = ta @ m0 @ ta_inv
            e = np.zeros(6)
            e[1 if pl == 0 else 3] = f
            e[0 if pl == 0 else 2] = f * length / 2
            za = np.linalg.solve(eye - ma, e)
            z0 = ta_inv @ za                     # at the ring start, before the turn reaches a
            col_x, col_y = [], []
            for i in self.bpm:
                zi = T[int(i)] @ (z0 if i >= aj else m0 @ z0)
                col_x.append(zi[0]); col_y.append(zi[2])
            cols.append(np.concatenate([col_x, col_y]))
        M = np.array(cols).T
        if with_dispersion:
            M = np.column_stack([M, self.dispersion(ring, df_hz)])
        return M

    def dispersion(self, ring, df_hz: float) -> np.ndarray:
        """Orbit change per Hz of RF (central difference on find_orbit6)."""
        f0 = ring.get_rf_frequency()
        out = []
        for s in (+1, -1):
            r = ring.deepcopy()
            r.set_rf_frequency(f0 + s * df_hz)
            _, o = at.find_orbit6(r, refpts=self.bpm)
            out.append(np.concatenate([o[:, 0], o[:, 2]]))
        return (out[0] - out[1]) / (2 * df_hz)


def kick(element, plane: int) -> float:
    """Kick (rad) a steerer puts on its element: KickAngle where there is
    one, else the integrated dipole term of a host magnet (x: -PolynomB[0] L,
    y: PolynomA[0] L)."""
    ka = np.asarray(getattr(element, "KickAngle", (0.0, 0.0)), float)
    length = float(getattr(element, "Length", 0.0) or 0.0)
    if length:
        if plane == 0:
            ka = ka + np.array([-float(np.atleast_1d(element.PolynomB)[0]) * length, 0.0])
        else:
            ka = ka + np.array([0.0, float(np.atleast_1d(element.PolynomA)[0]) * length])
    return float(ka[plane])


class GroupModel:
    def __init__(self, ring: at.Lattice, lm, ts, setup: FacilitySetup, response: OrbitResponse,
                 group_specs: Sequence[dict]):
        self.cs = SimControlSystem(ring, lm, ts, orbit_device=setup.orbit_device,
                                   orbit_properties=setup.orbit_properties)
        asyncio.run(self.cs.settle_supplies())
        self._base = copy.deepcopy(self.cs.sim.acc)
        self.setup, self.response = setup, response
        prop = setup.supply_property
        self.groups: list[ParameterGroup] = with_nominal(group_specs, self.read)
        names = {e.FamName: k for k, e in enumerate(self.cs.ring)}
        steer = {s.supply: s for s in setup.steerers}
        index, plane, factor = [], [], []
        for dev, step in zip(response.steerers, response.steps):
            s = steer[dev]
            i0 = self.read(dev, prop)
            pl = 0 if s.plane == "x" else 1
            k = []
            for v in (i0 + step, i0 - step):
                self.reset()
                self.put({(dev, prop): v})
                k.append(kick(self.cs.ring[names[s.element]], pl))
            index.append(names[s.element]); plane.append(pl); factor.append((k[0] - k[1]) / (2 * step))
        self.reset()
        self.orm = OrmModel(lambda: self.cs.ring, index, plane, factor, response.bpm_index,
                            [float(getattr(self.cs.ring[i], "Length", 0.0) or 0.0) for i in index])

    def read(self, dev: str, prop: str) -> float:
        return float(asyncio.run(self.cs.read(ReadCommand(id=dev, property=prop))))

    def reset(self):
        self.cs.sim.acc = copy.deepcopy(self._base)

    def put(self, values):
        """values: {(device, property): value}, through the liaison."""
        async def run():
            for (dev, prop), v in values.items():
                await self.cs.update(Command(id=dev, property=prop, value=v,
                                             behaviour_on_error=BehaviourOnError.stop))
        asyncio.run(run())

    def matrix(self, p: np.ndarray) -> np.ndarray:
        self.reset()
        self.put({(g.device, g.property): g.value(e) for g, e in zip(self.groups, p)})
        return self.orm.orm()

    def optics(self, p: np.ndarray) -> OpticsAtBpms:
        """Beta functions and dispersion at the BPMs with the groups at p."""
        self.reset()
        self.put({(g.device, g.property): g.value(e) for g, e in zip(self.groups, p)})
        idx = list(self.response.bpm_index)
        _, _, ed = self.cs.ring.get_optics(refpts=idx)
        return OpticsAtBpms(bpms=self.response.bpms, s=ed.s_pos.tolist(), beta_x=ed.beta[:, 0].tolist(),
                            beta_y=ed.beta[:, 1].tolist(), eta_x=ed.dispersion[:, 0].tolist())


