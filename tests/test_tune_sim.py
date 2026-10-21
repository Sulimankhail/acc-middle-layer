"""Tune correction, closed loop on the in-process sim (BESSY II, knobs Q3 /
Q4): errors on every quadrupole supply move the tunes, the measured tune
response brings them back to the nominal ones. Needs dt4acc (BESSY II setup)
and lat2db; skipped otherwise."""
import asyncio

import numpy as np
import pytest

pytest.importorskip("dt4acc")
pytest.importorskip("lat2db")


def test_tune_correction_restores_nominal_tunes():
    from dt4acc_lib.model.utils.command import BehaviourOnError, Command, ReadCommand

    from acc_middle_layer.apps import tune
    from acc_middle_layer.apps.loco import groups
    from acc_middle_layer.control.sim import SimControlSystem
    from acc_middle_layer.facility import bessyii

    yp, lm, ts = bessyii.managers()
    setup = bessyii.setup("sim")
    assert set(setup.tune_knobs) == {"Q3", "Q4"} and all(setup.tune_knobs.values())

    async def closed_loop():
        cs = SimControlSystem(bessyii.lattice(), lm, ts, orbit_device=setup.orbit_device,
                              orbit_properties=setup.orbit_properties, tune_device=setup.tune_device,
                              tune_properties=setup.tune_properties)
        await cs.settle_supplies()
        nominal = await tune.read_tunes(cs, setup)
        rng = np.random.default_rng(1)
        for g in groups.by_supply(setup, yp, lm):
            i0 = await cs.read(ReadCommand(id=g["device"], property=g["property"]))
            await cs.update(Command(id=g["device"], property=g["property"], value=i0 * (1 + 2e-3 * rng.standard_normal()),
                                    behaviour_on_error=BehaviourOnError.stop))
        off = await tune.read_tunes(cs, setup)
        knobs = await tune.knobs(cs, setup)
        run = await tune.measure(cs, setup, knobs, 1e-3)
        resp = tune.analyse(run, setup, knobs, off)
        corr = await tune.correct(cs, setup, resp, nominal, tolerance=1e-4)
        return nominal, off, resp, corr

    nominal, off, resp, corr = asyncio.run(closed_loop())
    assert np.abs(off - nominal).max() > 1e-3            # the errors moved the tunes
    assert resp.matrix_array().shape == (2, 2)
    assert corr.converged and corr.condition_number < 10
    assert np.abs(np.asarray(corr.iterations[-1].tunes_after) - nominal).max() < 1e-4
