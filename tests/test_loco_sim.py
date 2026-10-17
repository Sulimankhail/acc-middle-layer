"""Closed loop on the in-process sim (MAX IV R1): errors on the quadrupole
supplies, steerer response through the Measurement Execution Engine, LOCO by
supply recovers them. Needs dt4acc (generated R1 setup) and the R1 lattice
(DT4ACC_LATTICE_FILE); skipped otherwise."""
import asyncio
import os
from pathlib import Path

import numpy as np
import pytest

LATTICE = os.environ.get("DT4ACC_LATTICE_FILE")
pytest.importorskip("dt4acc")
pytestmark = pytest.mark.skipif(not LATTICE or not Path(LATTICE).exists(), reason="R1 lattice not available")


def test_loco_by_supply_recovers_injected_errors(tmp_path):
    from dt4acc.core.bl import handle_lattice
    from dt4acc_lib.model.utils.command import BehaviourOnError, Command, ReadCommand

    from acc_middle_layer.apps.loco import groups, run
    from acc_middle_layer.apps.loco.measure import measure
    from acc_middle_layer.control.sim import SimControlSystem
    from acc_middle_layer.core.models import LocoMeasurement, OrbitResponse
    from acc_middle_layer.facility import maxiv_r1
    from acc_middle_layer.facility.base import bpm_index

    _, lm, ts = maxiv_r1.managers()
    setup = maxiv_r1.setup("sim", lattice_file=LATTICE)
    setup.steerers = [s for s in setup.steerers if s.plane == "x"][:2] + \
                     [s for s in setup.steerers if s.plane == "y"][:2]
    handle_lattice.lattice_loader.set_lattice_file(Path(LATTICE))
    ring = handle_lattice.lattice_loader.load()
    err = 2e-3 * np.random.default_rng(3).standard_normal(len(setup.quadrupole_supplies))

    async def machine_and_measure():
        cs = SimControlSystem(ring, lm, ts, orbit_device=setup.orbit_device)
        await cs.settle_supplies()
        for dev, e in zip(setup.quadrupole_supplies, err):
            i0 = await cs.read(ReadCommand(id=dev, property="set_current"))
            await cs.update(Command(id=dev, property="set_current", value=i0 * (1 + e),
                                    behaviour_on_error=BehaviourOnError.stop))
        return await measure(cs, setup, ts, bpm_index(setup, ring), tmp_path, stable=0, timeout=0)

    m = asyncio.run(machine_and_measure())
    assert LocoMeasurement.load(tmp_path / "loco_measurement.json") == m
    resp = OrbitResponse.load(m.orbit_response)
    assert np.shape(resp.matrix) == (2 * len(setup.bpms), 4)

    yp = maxiv_r1.managers()[0]
    specs = groups.by_supply(setup, yp, lm)
    assert [g["device"] for g in specs] == setup.quadrupole_supplies
    result = run.fit(resp, setup, ring, lm, ts, groups=specs, truth=err, n_iter=4, log=lambda *_: None)
    assert result.model_check["model_at_truth_vs_measured"] < 1e-4
    assert np.abs(result.fit_minus_truth()).max() < 1e-5
    assert result.chi2[-1] < 1e-3 * result.chi2[0]
