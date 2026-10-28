"""LOCO step 0: qualify the control system interface before a measurement --
for a few steerers per plane, the RF and some quadrupole supplies: write a
step, read it back, time the response and the settling of the orbit (and
tunes), write the old value back. Writes a Qualification (JSON) with
suggested settle parameters for the measurement.

    python examples/qualify_control.py --facility bessyii --control epics --prefix P --steerers 3 --rf-step 200 --quads 2
    python examples/qualify_control.py --facility bessyii --control sim
"""
import argparse
import asyncio
import importlib
import os
from pathlib import Path

from acc_middle_layer.apps.qualify import qualify


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--facility", choices=("maxiv_r1", "bessyii"), default="bessyii")
    p.add_argument("--control", choices=("sim", "tango", "epics"), default="sim")
    p.add_argument("--prefix", default=os.environ.get("DT4ACC_PREFIX", ""))
    p.add_argument("--lattice", default=None)
    p.add_argument("--steerers", type=int, default=2, help="per plane")
    p.add_argument("--kick", type=float, default=2e-5, help="rad")
    p.add_argument("--rf-step", type=float, default=0.0, help="Hz (0: not the RF)")
    p.add_argument("--quads", type=int, default=0, help="quadrupole supplies")
    p.add_argument("--quad-step", type=float, default=1e-3, help="relative")
    p.add_argument("--stable", type=float, default=3.0, help="s unchanged = settled")
    p.add_argument("--timeout", type=float, default=30.0, help="s")
    p.add_argument("--poll", type=float, default=0.1, help="s")
    p.add_argument("--out", default=None, help="default results/<facility>/qualify_<control>/qualification.json")
    return p.parse_args()


async def main(a):
    fac = importlib.import_module(f"acc_middle_layer.facility.{a.facility}")
    _, lm, ts = fac.managers()
    setup = fac.setup(a.control, lattice_file=a.lattice)
    if a.control == "sim":
        from acc_middle_layer.control.sim import SimControlSystem
        cs = SimControlSystem(fac.lattice(a.lattice), lm, ts, orbit_device=setup.orbit_device,
                              orbit_properties=setup.orbit_properties, tune_device=setup.tune_device,
                              tune_properties=setup.tune_properties)
        await cs.settle_supplies()
    elif a.control == "tango":
        from acc_middle_layer.control.tango import TangoControlSystem
        cs = TangoControlSystem(setup.attribute_of)
    else:
        from acc_middle_layer.control.epics import EpicsControlSystem
        cs = EpicsControlSystem(a.prefix, setup.attribute_of)
    print(f"qualifying {setup.name} over {a.control}" + (f", prefix {a.prefix}" if a.prefix else ""), flush=True)
    q = await qualify(cs, setup, ts, n_steerers=a.steerers, kick=a.kick, rf_step_hz=a.rf_step, n_quadrupoles=a.quads,
                      quad_step=a.quad_step, stable=a.stable, timeout=a.timeout, poll=a.poll,
                      log=lambda s: print(s, flush=True))
    await cs.close()
    out = Path(a.out or f"results/{a.facility}/qualify_{a.control}/qualification.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    q.save(out)
    print(f"{'PASSED' if q.passed else 'NOT PASSED'}: {q.counts}; longest gap between updates {q.max_update_gap} s; "
          f"suggested stable {q.suggested_stable} s, timeout {q.suggested_timeout} s; {q.seconds:.0f} s; {out}")


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
