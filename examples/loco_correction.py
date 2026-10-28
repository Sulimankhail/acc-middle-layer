"""LOCO correction loop, closed loop on any facility:

  nominal       measure + fit the machine as it is (LOCO should find ~0)
  errors        put errors on the parameter groups, measure + fit
  corrected_k   apply the fit (apps.loco.correct), measure + fit again

Each state is a LocoMeasurement + LocoResult (with design / fitted /
injected optics), each correction a Correction; the LocoCampaign lists them.
The injected error of a state is read from the machine: every group's value
now against its value before the errors went in.

    python examples/loco_correction.py --facility bessyii --control sim
    python examples/loco_correction.py --facility bessyii --control epics --prefix P
    python examples/plot_loco_campaign.py results/bessyii/correction_sim/campaign.json   # plots
"""
from __future__ import annotations

import argparse
import asyncio
import importlib
import os
from pathlib import Path

import numpy as np
from dt4acc_lib.model.utils.command import BehaviourOnError, Command, ReadCommand

from acc_middle_layer.apps.loco import correct as loco_correct
from acc_middle_layer.apps.loco import groups as loco_groups
from acc_middle_layer.apps.loco import run as loco_run
from acc_middle_layer.apps.loco.measure import measure as loco_measure
from acc_middle_layer.core.models import LocoCampaign, LocoFitPlan, LocoResult, LocoState, OrbitResponse
from acc_middle_layer.facility.base import bpm_index


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--facility", choices=("maxiv_r1", "bessyii"), default="bessyii")
    p.add_argument("--control", choices=("sim", "tango", "epics"), default="sim")
    p.add_argument("--prefix", default=os.environ.get("DT4ACC_PREFIX", ""))
    p.add_argument("--lattice", default=None)
    p.add_argument("--steerers", type=int, default=0)
    p.add_argument("--kick", type=float, default=2e-5)
    p.add_argument("--groups", choices=("supply", "magnet"), default="supply")
    p.add_argument("--skew", action="store_true")
    p.add_argument("--error", type=float, default=2e-3)
    p.add_argument("--skew-error", type=float, default=0.5)
    p.add_argument("--corrections", type=int, default=1)
    p.add_argument("--no-nominal", action="store_true", help="skip the measurement before the errors")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--iter", type=int, default=6)
    p.add_argument("--jacobian-in", default=None,
                   help="LocoJacobian (.json / .json.gz) for the stages with a fixed Jacobian")
    p.add_argument("--jacobian-out", default=None, help="save the LocoJacobian (.json / .json.gz)")
    p.add_argument("--fit-plan", default=None,
                   help="LocoFitPlan JSON (fit stages, gains, options; e.g. examples/fit_plans/); default: one stage, all groups, --iter iterations")
    p.add_argument("--out", default=None)
    return p.parse_args()


class Session:
    def __init__(self, a):
        self.a = a
        self.fac = importlib.import_module(f"acc_middle_layer.facility.{a.facility}")
        self.yp, self.lm, self.ts = self.fac.managers()
        self.setup = self.fac.setup(a.control, lattice_file=a.lattice)
        if a.steerers:
            self.setup.steerers = [s for s in self.setup.steerers if s.plane == "x"][:a.steerers] + \
                                  [s for s in self.setup.steerers if s.plane == "y"][:a.steerers]
        self.ring = self.fac.lattice(a.lattice)
        self.idx = bpm_index(self.setup, self.ring)
        specs = (loco_groups.by_supply if a.groups == "supply" else loco_groups.by_magnet)(self.setup, self.yp, self.lm)
        if a.skew:
            specs += loco_groups.skew(self.setup, self.yp, self.lm)
        self.specs = specs
        self.out = Path(a.out)
        self._sim = None

    async def cs(self):
        """The control system for one phase (the sim keeps its state)."""
        if self.a.control == "sim":
            if self._sim is None:
                from acc_middle_layer.control.sim import SimControlSystem
                self._sim = SimControlSystem(self.ring, self.lm, self.ts, orbit_device=self.setup.orbit_device,
                                             orbit_properties=self.setup.orbit_properties)
                await self._sim.settle_supplies()
            return self._sim
        if self.a.control == "tango":
            from acc_middle_layer.control.tango import TangoControlSystem
            return TangoControlSystem(self.setup.attribute_of)
        from acc_middle_layer.control.epics import EpicsControlSystem
        return EpicsControlSystem(self.a.prefix, self.setup.attribute_of)

    async def values(self, cs):
        return np.array([float(await cs.read(ReadCommand(id=g["device"], property=g["property"]))) for g in self.specs])

    def truth(self, now, nominal):
        return np.array([(v - v0) / g.get("scale", 1.0) if g.get("mode") == "absolute" else v / v0 - 1
                         for g, v, v0 in zip(self.specs, now, nominal)])

    async def measure_state(self, label, nominal):
        cs = await self.cs()
        truth = self.truth(await self.values(cs), nominal)
        m = await loco_measure(cs, self.setup, self.ts, self.idx, self.out / label, kick=self.a.kick,
                               notes=dict(state=label, injected={g["device"]: t for g, t in zip(self.specs, truth)}))
        if cs is not self._sim:
            await cs.close()
        return m, truth

    def fit_state(self, label, m, truth):
        resp = OrbitResponse.load(m.orbit_response)
        plan = LocoFitPlan.load(self.a.fit_plan) if self.a.fit_plan else None
        r = loco_run.fit(resp, self.setup, self.ring, self.lm, self.ts, groups=self.specs, truth=truth,
                         n_iter=self.a.iter, plan=plan, response_file=m.orbit_response,
                         jacobian_file=self.a.jacobian_in, jacobian_out=self.a.jacobian_out)
        path = r.save(self.out / label / "loco_result.json")
        d = r.fit_minus_truth()
        bb = r.fitted_optics.array("beta_x") / r.design_optics.array("beta_x") - 1
        print(f"[{label}] injected rms {truth.std():.2e}; fitted - injected rms {d.std():.2e}; "
              f"fitted beta-beat x rms {100 * bb.std():.3f} %", flush=True)
        return r, path


async def nominal_values(sess):
    cs = await sess.cs()
    v = await sess.values(cs)
    if cs is not sess._sim:
        await cs.close()
    return v


async def inject(sess):
    cs = await sess.cs()
    rng = np.random.default_rng(sess.a.seed)
    for g in sess.specs:
        absolute = g.get("mode") == "absolute"
        e = (sess.a.skew_error if absolute else sess.a.error) * rng.standard_normal()
        v0 = float(await cs.read(ReadCommand(id=g["device"], property=g["property"])))
        await cs.update(Command(id=g["device"], property=g["property"],
                                value=v0 + e * g.get("scale", 1.0) if absolute else v0 * (1 + e),
                                behaviour_on_error=BehaviourOnError.stop))
    if cs is not sess._sim:
        await cs.close()


async def apply_correction(sess, result: LocoResult, result_file, out):
    cs = await sess.cs()
    c = await loco_correct.apply(cs, result, result_file=str(result_file), out=out)
    if cs is not sess._sim:
        await cs.close()
    return c


async def main(a):
    """One event loop for the whole campaign: PyTango's asyncio mode binds
    to the first loop it is used in."""
    a.out = a.out or f"results/{a.facility}/correction_{a.control}"
    sess = Session(a)
    sess.out.mkdir(parents=True, exist_ok=True)
    camp = LocoCampaign(facility=sess.setup.name, control_system=a.control, groups=a.groups + ("+skew" if a.skew else ""),
                        notes=dict(error=a.error, skew_error=a.skew_error, seed=a.seed, kick=a.kick,
                                   n_steerers=len(sess.setup.steerers), n_groups=len(sess.specs)))
    nominal = await nominal_values(sess)

    async def state(label):
        m, truth = await sess.measure_state(label, nominal)
        r, path = await asyncio.to_thread(sess.fit_state, label, m, truth)   # the model runs its own loop
        # paths relative to the campaign file: the campaign can be moved / fetched
        camp.states.append(LocoState(label=label, measurement=f"{label}/loco_measurement.json",
                                     result=f"{label}/loco_result.json"))
        camp.save(sess.out / "campaign.json")
        return r, path

    if not a.no_nominal:
        await state("nominal")
    await inject(sess)
    r, path = await state("errors")
    for k in range(1, a.corrections + 1):
        corr_file = sess.out / f"correction_{k}.json"
        await apply_correction(sess, r, path, corr_file)
        camp.states[-1].correction = corr_file.name
        r, path = await state(f"corrected_{k}")
    print("campaign:", sess.out / "campaign.json")


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
