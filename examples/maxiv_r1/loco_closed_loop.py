"""LOCO closed loop on MAX IV R1, by power supply (MML's QuadFit 1):

  1. errors onto the SQFI / SQFO supplies (nominal x (1 + e)),
  2. LOCO stage 1, measure (apps.loco.measure: steerer response [+ RF
     response]) -> OrbitResponse [+ Dispersion], LocoMeasurement,
  3. LOCO stage 3, fit by supply (apps.loco.by_supply) -> LocoResult,
  4. fitted vs injected.

    python examples/maxiv_r1/loco_closed_loop.py --control sim   --steerers 4 --out results/maxiv_r1/sim
    python examples/maxiv_r1/loco_closed_loop.py --control tango --out results/maxiv_r1/twin   # TANGO_HOST of a twin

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
from acc_middle_layer.facility import maxiv_r1
from acc_middle_layer.facility.base import bpm_index


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--control", choices=("sim", "tango"), default="sim")
    p.add_argument("--lattice", default=os.environ.get("DT4ACC_LATTICE_FILE"))
    p.add_argument("--steerers", type=int, default=0, help="first N HCM and N VCM only (0: all)")
    p.add_argument("--kick", type=float, default=2e-5, help="rad")
    p.add_argument("--rf-step", type=float, default=0.0, help="Hz on the RF supply (0: no dispersion)")
    p.add_argument("--error", type=float, default=2e-3, help="rms relative error on the quadrupole supplies")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--iter", type=int, default=6)
    p.add_argument("--out", default="results/maxiv_r1/loco")
    return p.parse_args()


def load_ring(path):
    from pathlib import Path as P

    from dt4acc.core.bl import handle_lattice

    handle_lattice.lattice_loader.set_lattice_file(P(path))
    return handle_lattice.lattice_loader.load()


async def measure(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    yp, lm, ts = maxiv_r1.managers()
    setup = maxiv_r1.setup(a.control, lattice_file=a.lattice)
    if a.steerers:
        hcm = [s for s in setup.steerers if s.plane == "x"][:a.steerers]
        vcm = [s for s in setup.steerers if s.plane == "y"][:a.steerers]
        setup.steerers = hcm + vcm
    ring = load_ring(a.lattice)
    idx = bpm_index(setup, ring)

    if a.control == "sim":
        from acc_middle_layer.control.sim import SimControlSystem
        cs = SimControlSystem(ring, lm, ts, orbit_device=setup.orbit_device)
        await cs.settle_supplies()                       # as the twin at start-up
    else:
        from acc_middle_layer.control.tango import TangoControlSystem
        cs = TangoControlSystem(setup.attribute_of)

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
    setup, ring, err, m = asyncio.run(measure(a))
    # 3. LOCO stage 3: fit by supply (offline: needs no control system)
    _, lm, ts = maxiv_r1.managers()
    resp = OrbitResponse.load(m.orbit_response)
    result = by_supply.fit(resp, setup, ring, lm, ts, truth=err, n_iter=a.iter, response_file=m.orbit_response)
    result.save(Path(a.out) / "loco_result.json")
    d = result.fit_minus_truth()
    print(f"4. fitted - injected: rms {d.std():.2e}, max {np.abs(d).max():.2e} (injected rms {err.std():.2e})")


if __name__ == "__main__":
    main(parse_args())
