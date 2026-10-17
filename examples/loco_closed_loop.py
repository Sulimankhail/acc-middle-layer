"""LOCO closed loop by power supply (MML's QuadFit 1), on any facility:

  1. errors onto the SQFI / SQFO supplies (nominal x (1 + e)),
  2. LOCO stage 1, measure (apps.loco.measure: steerer response [+ RF
     response]) -> OrbitResponse [+ Dispersion], LocoMeasurement,
  3. LOCO stage 3, fit by supply (apps.loco.by_supply) -> LocoResult,
  4. fitted vs injected.

    python examples/loco_closed_loop.py --facility maxiv_r1 --control sim   --steerers 4
    python examples/loco_closed_loop.py --facility maxiv_r1 --control tango             # TANGO_HOST of a twin
    python examples/loco_closed_loop.py --facility bessyii  --control epics --prefix P  # EPICS twin, PV prefix P

Every artefact is saved as its data model (JSON): the MeasurementRun, the
OrbitResponse, the LocoResult.
"""
from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

import numpy as np
from dt4acc_lib.model.utils.command import BehaviourOnError, Command, ReadCommand

from acc_middle_layer.apps.loco import by_supply
from acc_middle_layer.apps.loco.measure import measure as loco_measure
from acc_middle_layer.core.models import OrbitResponse
import importlib

from acc_middle_layer.facility.base import bpm_index


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--facility", choices=("maxiv_r1", "bessyii"), default="maxiv_r1")
    p.add_argument("--control", choices=("sim", "tango", "epics"), default="sim")
    p.add_argument("--prefix", default=os.environ.get("DT4ACC_PREFIX", ""), help="EPICS PV prefix")
    p.add_argument("--lattice", default=None, help="facility default if not given")
    p.add_argument("--steerers", type=int, default=0, help="first N HCM and N VCM only (0: all)")
    p.add_argument("--kick", type=float, default=2e-5, help="rad")
    p.add_argument("--rf-step", type=float, default=0.0, help="Hz on the RF supply (0: no dispersion)")
    p.add_argument("--error", type=float, default=2e-3, help="rms relative error on the quadrupole supplies")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--iter", type=int, default=6)
    p.add_argument("--out", default=None, help="default results/<facility>/loco_<control>")
    return p.parse_args()


def facility(a):
    return importlib.import_module(f"acc_middle_layer.facility.{a.facility}")


async def measure(a):
    fac = facility(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _, lm, ts = fac.managers()
    setup = fac.setup(a.control, lattice_file=a.lattice)
    if a.steerers:
        setup.steerers = [s for s in setup.steerers if s.plane == "x"][:a.steerers] + \
                         [s for s in setup.steerers if s.plane == "y"][:a.steerers]
    ring = fac.lattice(a.lattice)
    idx = bpm_index(setup, ring)

    if a.control == "sim":
        from acc_middle_layer.control.sim import SimControlSystem
        cs = SimControlSystem(ring, lm, ts, orbit_device=setup.orbit_device, orbit_properties=setup.orbit_properties)
        await cs.settle_supplies()                       # as the twin at start-up
    elif a.control == "tango":
        from acc_middle_layer.control.tango import TangoControlSystem
        cs = TangoControlSystem(setup.attribute_of)
    else:
        from acc_middle_layer.control.epics import EpicsControlSystem
        cs = EpicsControlSystem(a.prefix, setup.attribute_of)

    # 1. the "machine": quadrupole supplies at nominal x (1 + e)
    err = a.error * np.random.default_rng(a.seed).standard_normal(len(setup.quadrupole_supplies))
    for dev, e in zip(setup.quadrupole_supplies, err):
        i0 = await cs.read(ReadCommand(id=dev, property=setup.supply_property))
        await cs.update(Command(id=dev, property=setup.supply_property, value=i0 * (1 + e),
                                behaviour_on_error=BehaviourOnError.stop))
    print(f"{len(err)} quadrupole supplies changed, rms {err.std():.2e}", flush=True)

    # 2. LOCO stage 1: measure
    m = await loco_measure(cs, setup, ts, idx, out, kick=a.kick, rf_step=a.rf_step or None,
                           notes=dict(injected=dict(zip(setup.quadrupole_supplies, err.tolist())), seed=a.seed))
    await cs.close()
    print(f"measured: {m.orbit_response}" + (f", {m.dispersion}" if m.dispersion else ""), flush=True)
    return setup, ring, err, m


def main(a):
    a.out = a.out or f"results/{a.facility}/loco_{a.control}"
    setup, ring, err, m = asyncio.run(measure(a))
    # 3. LOCO stage 3: fit by supply (offline: needs no control system)
    _, lm, ts = facility(a).managers()
    resp = OrbitResponse.load(m.orbit_response)
    result = by_supply.fit(resp, setup, ring, lm, ts, truth=err, n_iter=a.iter, response_file=m.orbit_response)
    result.save(Path(a.out) / "loco_result.json")
    d = result.fit_minus_truth()
    print(f"4. fitted - injected: rms {d.std():.2e}, max {np.abs(d).max():.2e} (injected rms {err.std():.2e})")


if __name__ == "__main__":
    main(parse_args())
