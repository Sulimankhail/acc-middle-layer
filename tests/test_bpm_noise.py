"""BPM noise: measured per BPM (apps.bpm_noise), used as LOCO weights
(apps.loco.run.row_sigma): noisy BPMs weigh less and the fit gets closer;
a stuck BPM cannot take over (floor); stuck and noisy BPMs are listed."""
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from acc_middle_layer.apps import bpm_noise
from acc_middle_layer.apps.loco.fit import Loco
from acc_middle_layer.apps.loco.run import row_sigma
from acc_middle_layer.core.models import BpmNoise, FitOptions

from test_loco_fit_options import N_COLS, N_P, N_ROWS, P_TRUE, measured, model
from test_loco_jacobian import RESPONSE

N_BPM = N_ROWS // 2


def noise(std_x, std_y, bpms=None):
    bpms = bpms or RESPONSE.bpms
    return BpmNoise(facility="synthetic", control_system="sim", bpms=bpms, bpm_index=list(range(len(bpms))),
                    n_reads=10, interval=0.0, mean_x=[0.0] * len(bpms), mean_y=[0.0] * len(bpms),
                    std_x=list(std_x), std_y=list(std_y))


def test_weights_from_measured_noise_fit_closer():
    """a few BPMs 30 times noisier: with their measured sigma the fit is closer than with one sigma"""
    s = np.full(N_ROWS, 1e-4)
    s[[1, 4, 8]] = 3e-3
    rng = np.random.default_rng(5)
    err = {"uniform": [], "measured": []}
    for _ in range(30):
        # no gains: the weights alone decide
        m = measured(g=np.ones(N_ROWS), c=np.ones(N_COLS)) + s[:, None] * rng.standard_normal((N_ROWS, N_COLS))
        for kind, sigma in (("uniform", np.full((N_ROWS, N_COLS), 1e-4)), ("measured", np.repeat(s[:, None], N_COLS, 1))):
            r = Loco(model, m, sigma=sigma, fit_bpm_gain=False, fit_steerer_gain=False).fit(
                np.zeros(N_P), FitOptions(max_iter=10), log=lambda *_: None)
            err[kind].append(np.abs(r.params - P_TRUE).max())
    assert np.mean(err["measured"]) < 0.5 * np.mean(err["uniform"])


def test_row_sigma_floor_fallback_and_checks():
    rows, info = row_sigma(RESPONSE, bpm_sigma=1e-6)
    assert np.all(rows == 1e-6) and info["source"] == "uniform"
    std = np.full(N_BPM, 2e-6)
    std[0] = 0.0                       # stuck
    std[1] = 1e-4                      # noisy
    rows, info = row_sigma(RESPONSE, bpm_sigma=1e-6, noise=noise(std, std), noise_floor=0.1)
    assert rows[0] == pytest.approx(0.1 * 2e-6)          # floor, not 0
    assert rows[1] == 1e-4 and rows[2] == 2e-6
    assert info["zero_noise"] == [f"{RESPONSE.bpms[0]}:x", f"{RESPONSE.bpms[0]}:y"]
    assert info["noisy"] == [f"{RESPONSE.bpms[1]}:x", f"{RESPONSE.bpms[1]}:y"]
    # a twin: no noise at all -> one sigma, said so
    rows, info = row_sigma(RESPONSE, bpm_sigma=1e-6, noise=noise([0.0] * N_BPM, [0.0] * N_BPM))
    assert np.all(rows == 1e-6) and info["source"].startswith("uniform")
    with pytest.raises(ValueError, match="other BPMs"):
        row_sigma(RESPONSE, bpm_sigma=1e-6, noise=noise(std, std, bpms=[f"X{i}" for i in range(N_BPM)]))


def test_measure_on_a_noisy_orbit():
    sig = np.linspace(1e-6, 5e-6, N_BPM)
    rng = np.random.default_rng(2)

    class CS:
        async def read(self, cmd):
            plane = 0 if cmd.property == "ox" else 1
            return 1e-4 * (plane + 1) + sig * rng.standard_normal(N_BPM)

    setup = SimpleNamespace(name="synthetic", control_system="sim", bpms=RESPONSE.bpms, orbit_device="orbit",
                            orbit_properties={"x": "ox", "y": "oy"})
    n = asyncio.run(bpm_noise.measure(CS(), setup, list(range(N_BPM)), n_reads=400))
    np.testing.assert_allclose(n.std_x, sig, rtol=0.15)
    np.testing.assert_allclose(n.mean_y, 2e-4, atol=1e-6)
    assert np.shape(n.readings) == (400, 2 * N_BPM)
    with pytest.raises(ValueError):
        asyncio.run(bpm_noise.measure(CS(), setup, list(range(N_BPM)), n_reads=1))


def test_sim_orbit_noise_on_bessyii():
    pytest.importorskip("dt4acc")
    from dt4acc_lib.model.utils.command import ReadCommand

    from acc_middle_layer.control.sim import SimControlSystem
    from acc_middle_layer.facility import bessyii
    from acc_middle_layer.facility.base import bpm_index

    _, lm, ts = bessyii.managers()
    setup = bessyii.setup("sim")
    ring = bessyii.lattice()
    idx = bpm_index(setup, ring)
    sigma = np.zeros((len(ring), 2))
    sigma[idx, 0], sigma[idx, 1] = 2e-6, 1e-6
    cs = SimControlSystem(ring, lm, ts, orbit_device=setup.orbit_device, orbit_properties=setup.orbit_properties,
                          orbit_noise=sigma, noise_seed=3)
    n = asyncio.run(bpm_noise.measure(cs, setup, idx, n_reads=200))
    assert np.median(n.std_x) == pytest.approx(2e-6, rel=0.1)
    assert np.median(n.std_y) == pytest.approx(1e-6, rel=0.1)
    quiet = SimControlSystem(ring, lm, ts, orbit_device=setup.orbit_device, orbit_properties=setup.orbit_properties)
    x = ReadCommand(id=setup.orbit_device, property=setup.orbit_properties["x"])
    a, b = (asyncio.run(quiet.read(x)) for _ in range(2))
    np.testing.assert_array_equal(a, b)     # without noise the orbit is the model's
