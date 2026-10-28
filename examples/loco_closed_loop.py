"""LOCO closed loop on any facility, with a choice of parameter groups
(--groups supply: MML QuadFit 1, magnet: QuadFit 5; --skew: + skew
quadrupole supplies, SkewFit):

  1. errors onto those groups (relative; skew: absolute, A),
  2. LOCO stage 1, measure (apps.loco.measure: steerer response [+ RF
     response]) -> OrbitResponse [+ Dispersion], LocoMeasurement,
  3. LOCO stage 3, fit those groups (apps.loco.run) -> LocoResult,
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

import importlib

from acc_middle_layer.apps.loco import groups as loco_groups
from acc_middle_layer.apps.loco import run as loco_run
from acc_middle_layer.apps.loco.measure import measure as loco_measure
from acc_middle_layer.core.models import LocoFitPlan, OrbitResponse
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
    p.add_argument("--groups", choices=("supply", "magnet"), default="supply")
    p.add_argument("--skew", action="store_true", help="also the skew quadrupole supplies")
    p.add_argument("--error", type=float, default=2e-3, help="rms relative error on the quadrupole groups")
    p.add_argument("--skew-error", type=float, default=0.5, help="rms error on the skew supplies, A")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--iter", type=int, default=6)
    p.add_argument("--jacobian-in", default=None,
                   help="LocoJacobian (.json / .json.gz) for the stages with a fixed Jacobian")
    p.add_argument("--jacobian-out", default=None, help="save the LocoJacobian (.json / .json.gz)")
    p.add_argument("--stable", type=float, default=3.0, help="s: the orbit unchanged this long = settled")
    p.add_argument("--timeout", type=float, default=10.0, help="s: settling at most")
    p.add_argument("--noise-reads", type=int, default=0,
                   help="measure BPM noise first (N orbit reads) and use it as the fit's weights")
    p.add_argument("--uniform-weights", action="store_true", help="one sigma for every BPM even with --noise-reads")
    p.add_argument("--sim-bpm-noise", type=float, default=0.0, help="sim only: BPM noise sigma, m")
    p.add_argument("--sim-noisy-bpms", type=int, default=0, help="sim only: that many BPMs 30 times noisier")
    p.add_argument("--diagnostics", action="store_true",
                   help="after the fit: LocoDiagnostics (residuals, outliers, errors, correlation, dispersion) + plots")
    p.add_argument("--fit-plan", default=None,
                   help="LocoFitPlan JSON (fit stages, gains, options; e.g. examples/fit_plans/); default: one stage, all groups, --iter iterations")
    p.add_argument("--out", default=None, help="default results/<facility>/loco_<control>")
    return p.parse_args()


def facility(a):
    return importlib.import_module(f"acc_middle_layer.facility.{a.facility}")


def group_specs(a, setup):
    yp, lm, _ = facility(a).managers()
    specs = (loco_groups.by_supply if a.groups == "supply" else loco_groups.by_magnet)(setup, yp, lm)
    if a.skew:
        specs += loco_groups.skew(setup, yp, lm)
    return specs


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
        noise = None
        if a.sim_bpm_noise:
            noise = np.zeros((len(ring), 2))
            noise[idx, :] = a.sim_bpm_noise
            noisy = np.random.default_rng(a.seed + 100).choice(idx, size=a.sim_noisy_bpms, replace=False)
            noise[noisy, :] *= 30
            print(f"sim: BPM noise {a.sim_bpm_noise:g} m, {a.sim_noisy_bpms} BPMs x 30: "
                  f"{sorted(ring[int(i)].FamName for i in noisy)}", flush=True)
        cs = SimControlSystem(ring, lm, ts, orbit_device=setup.orbit_device, orbit_properties=setup.orbit_properties,
                              orbit_noise=noise, noise_seed=a.seed)
        await cs.settle_supplies()                       # as the twin at start-up
    elif a.control == "tango":
        from acc_middle_layer.control.tango import TangoControlSystem
        cs = TangoControlSystem(setup.attribute_of)
    else:
        from acc_middle_layer.control.epics import EpicsControlSystem
        cs = EpicsControlSystem(a.prefix, setup.attribute_of)

    # 1. the "machine": errors on the groups (relative; skew: absolute, A)
    specs = group_specs(a, setup)
    rng = np.random.default_rng(a.seed)
    err = np.array([(a.skew_error if g.get("mode") == "absolute" else a.error) * rng.standard_normal()
                    for g in specs])
    for g, e in zip(specs, err):
        v0 = await cs.read(ReadCommand(id=g["device"], property=g["property"]))
        v = v0 + e * g.get("scale", 1.0) if g.get("mode") == "absolute" else v0 * (1 + e)
        await cs.update(Command(id=g["device"], property=g["property"], value=v,
                                behaviour_on_error=BehaviourOnError.stop))
    print(f"errors on {len(specs)} groups ({a.groups}{', skew' if a.skew else ''}), "
          f"relative rms {err[[g.get('mode') != 'absolute' for g in specs]].std():.2e}", flush=True)

    # 2. LOCO stage 1: measure
    from acc_middle_layer.apps.loco.diagnostics import HZ

    rf_step = a.rf_step / HZ[setup.rf_unit or "Hz"] if a.rf_step else None     # --rf-step is in Hz
    m = await loco_measure(cs, setup, ts, idx, out, kick=a.kick, rf_step=rf_step, noise_reads=a.noise_reads,
                           stable=a.stable, timeout=a.timeout,
                           notes=dict(injected={g["device"]: e for g, e in zip(specs, err.tolist())},
                                      groups=a.groups, skew=a.skew, seed=a.seed))
    await cs.close()
    print(f"measured: {m.orbit_response}" + (f", {m.dispersion}" if m.dispersion else ""), flush=True)
    return setup, ring, specs, err, m


def main(a):
    a.out = a.out or f"results/{a.facility}/loco_{a.control}"
    setup, ring, specs, err, m = asyncio.run(measure(a))
    # 3. LOCO stage 3: fit the groups (offline: needs no control system)
    _, lm, ts = facility(a).managers()
    resp = OrbitResponse.load(m.orbit_response)
    plan = LocoFitPlan.load(a.fit_plan) if a.fit_plan else None
    result = loco_run.fit(resp, setup, ring, lm, ts, groups=specs, truth=err, n_iter=a.iter, plan=plan,
                          jacobian_file=a.jacobian_in, jacobian_out=a.jacobian_out,
                          noise_file=None if a.uniform_weights else m.bpm_noise,
                          bpm_sigma=a.sim_bpm_noise or 1e-6,
                          response_file=m.orbit_response)
    result_file = result.save(Path(a.out) / "loco_result.json")
    d = result.fit_minus_truth()
    for kind in sorted({g.kind for g in result.groups}):
        k = np.array([g.kind == kind for g in result.groups])
        print(f"4. {kind:6s} ({k.sum()}): fitted - injected rms {d[k].std():.2e}, max {np.abs(d[k]).max():.2e} "
              f"(injected rms {err[k].std():.2e})")
    if a.diagnostics:
        from acc_middle_layer.apps.loco import diagnostics, plots
        from acc_middle_layer.core.models import Dispersion, LocoJacobian

        disp = Dispersion.load(m.dispersion) if m.dispersion else None
        jac = LocoJacobian.load(a.jacobian_in) if a.jacobian_in else None
        d = diagnostics.from_result(result, resp, setup, ring, lm, ts, dispersion=disp, jacobian=jac,
                                    result_file=str(result_file), response_file=m.orbit_response)
        d.save(Path(a.out) / "loco_diagnostics.json")
        print(f"5. diagnostics: chi2/N {d.chi2_per_n:.3g}, error scale {d.error_scale:.3g}, "
              f"outliers {d.outlier_bpms[:6]} {d.outlier_steerers[:6]}; strongest correlation "
              f"{d.strongest_correlations[0].a} / {d.strongest_correlations[0].b} {d.strongest_correlations[0].rho:+.2f}")
        for f in plots.diagnostics(result, resp, d, Path(a.out) / "plots"):
            print(f"   {f}")



if __name__ == "__main__":
    main(parse_args())
