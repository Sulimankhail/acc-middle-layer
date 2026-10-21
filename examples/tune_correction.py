"""Tune correction, closed loop on any facility:

  nominal    read the tunes: the target (plus --shift, if given)
  errors     relative errors on every quadrupole supply (--error, 0 = none)
  response   measure the tune response of the facility's tune knobs
  correct    step the knobs until the tunes are at the target

Writes the TuneResponse (+ its MeasurementRun) and the TuneCorrection.

    python examples/tune_correction.py --facility bessyii --control sim
    python examples/tune_correction.py --facility bessyii --control epics --prefix P
    python examples/tune_correction.py --facility maxiv_r1 --control tango --shift 0.005 -0.005
"""
from __future__ import annotations

import argparse
import asyncio
import importlib
import os
from pathlib import Path

import numpy as np
from dt4acc_lib.model.utils.command import BehaviourOnError, Command, ReadCommand

from acc_middle_layer.apps import tune
from acc_middle_layer.apps.loco import groups as loco_groups


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--facility", choices=("maxiv_r1", "bessyii"), default="bessyii")
    p.add_argument("--control", choices=("sim", "tango", "epics"), default="sim")
    p.add_argument("--prefix", default=os.environ.get("DT4ACC_PREFIX", ""))
    p.add_argument("--lattice", default=None)
    p.add_argument("--knobs", nargs="*", default=None, help="default: the facility's tune knobs")
    p.add_argument("--step", type=float, default=1e-3, help="relative knob step for the response")
    p.add_argument("--error", type=float, default=2e-3, help="rms relative error on every quadrupole supply")
    p.add_argument("--shift", type=float, nargs=2, default=(0.0, 0.0), help="target = nominal + shift")
    p.add_argument("--tolerance", type=float, default=1e-4)
    p.add_argument("--rcond", type=float, default=1e-3)
    p.add_argument("--max-iter", type=int, default=5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default=None)
    return p.parse_args()


async def control_system(a, fac, setup):
    if a.control == "sim":
        from acc_middle_layer.control.sim import SimControlSystem

        yp, lm, ts = fac.managers()
        cs = SimControlSystem(fac.lattice(a.lattice), lm, ts, orbit_device=setup.orbit_device,
                              orbit_properties=setup.orbit_properties, tune_device=setup.tune_device,
                              tune_properties=setup.tune_properties)
        await cs.settle_supplies()
        return cs
    if a.control == "tango":
        from acc_middle_layer.control.tango import TangoControlSystem

        return TangoControlSystem(setup.attribute_of)
    from acc_middle_layer.control.epics import EpicsControlSystem

    return EpicsControlSystem(a.prefix, setup.attribute_of)


async def inject(cs, a, setup, yp, lm):
    rng = np.random.default_rng(a.seed)
    for g in loco_groups.by_supply(setup, yp, lm):
        i0 = float(await cs.read(ReadCommand(id=g["device"], property=g["property"])))
        await cs.update(Command(id=g["device"], property=g["property"], value=i0 * (1 + a.error * rng.standard_normal()),
                                behaviour_on_error=BehaviourOnError.stop))
    await cs.settle(tune.tune_observables(setup), stable=3.0, timeout=10.0)


async def main(a):
    fac = importlib.import_module(f"acc_middle_layer.facility.{a.facility}")
    yp, lm, _ = fac.managers()
    setup = fac.setup(a.control, lattice_file=a.lattice)
    out = Path(a.out or f"results/{a.facility}/tune_{a.control}")
    out.mkdir(parents=True, exist_ok=True)
    cs = await control_system(a, fac, setup)
    try:
        nominal = await tune.read_tunes(cs, setup)
        target = nominal + np.asarray(a.shift)
        print(f"[nominal] tunes {nominal}; target {target}", flush=True)
        if a.error:
            await inject(cs, a, setup, yp, lm)
        q = await tune.read_tunes(cs, setup)
        print(f"[errors]  tunes {q}; off target {q - target}", flush=True)

        knobs = await tune.knobs(cs, setup, a.knobs)
        run = await tune.measure(cs, setup, knobs, a.step)
        run_file = run.save(out / "tune_response_run.json")
        resp = tune.analyse(run, setup, knobs, q, run_file=run_file.name)
        resp_file = resp.save(out / "tune_response.json")
        print(f"[response] knobs {[k.name for k in knobs]} ({[len(k.supplies) for k in knobs]} supplies)\n"
              f"           dq/dk =\n{resp.matrix_array()}", flush=True)

        corr = await tune.correct(cs, setup, resp, target, tolerance=a.tolerance, max_iter=a.max_iter,
                                  rcond=a.rcond, response_file=resp_file.name)
        corr.save(out / "tune_correction.json")
        for i, it in enumerate(corr.iterations, 1):
            print(f"[correct {i}] knob steps {np.round(it.knob_steps, 6)}; tunes {it.tunes_after}; "
                  f"off target {np.asarray(it.tunes_after) - target}", flush=True)
        print(f"converged {corr.converged} (condition {corr.condition_number:.1f}); out {out}")
    finally:
        await cs.close()


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
