"""LOCO diagnostics on the synthetic problem: parameter errors as the spread
of repeated fits, correlation, a broken BPM and a broken steerer found, the
plots written."""
import numpy as np
import pytest

from acc_middle_layer.apps.loco import plots
from acc_middle_layer.apps.loco.diagnostics import diagnose
from acc_middle_layer.apps.loco.fit import Loco
from acc_middle_layer.core.models import FitOptions, LocoDiagnostics, LocoResult, ParameterGroup

from test_loco_fit_options import GROUPS, N_COLS, N_P, N_ROWS, P_TRUE, model
from test_loco_jacobian import RESPONSE

BPMS, STEERERS, KEYS = RESPONSE.bpms, RESPONSE.steerers, [g.key for g in GROUPS]
SIGMA = 1e-3


def fit(m):
    return Loco(model, m, sigma=SIGMA, fit_bpm_gain=False, fit_steerer_gain=False).fit(
        np.zeros(N_P), FitOptions(max_iter=10), log=lambda *_: None)


def run(m, r):
    return diagnose(model, m, np.full(m.shape, SIGMA), r.params, r.bpm_gain, r.steerer_gain, bpms=BPMS,
                    steerers=STEERERS, groups=KEYS, facility="synthetic", fit_bpm_gain=False, fit_steerer_gain=False)


def test_errors_match_the_spread_of_repeated_fits():
    rng = np.random.default_rng(11)
    fitted = []
    for _ in range(200):
        m = model(P_TRUE) + SIGMA * rng.standard_normal((N_ROWS, N_COLS))
        fitted.append(fit(m).params)
    spread = np.std(fitted, axis=0)
    m = model(P_TRUE) + SIGMA * rng.standard_normal((N_ROWS, N_COLS))
    d = run(m, fit(m))
    np.testing.assert_allclose(d.parameter_error, spread, rtol=0.2)
    assert d.error_scale == pytest.approx(1.0, abs=0.25)        # the weights are right
    c = np.asarray(d.correlation)
    np.testing.assert_allclose(c, c.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(c), 1)
    assert np.all(np.abs(c) <= 1 + 1e-9)
    assert len(d.strongest_correlations) == N_P * (N_P - 1) // 2


@pytest.mark.parametrize("fault", ["bpm", "steerer"])
def test_a_broken_device_stands_out(fault):
    rng = np.random.default_rng(4)
    m = model(P_TRUE) + SIGMA * rng.standard_normal((N_ROWS, N_COLS))
    if fault == "bpm":
        m[2, :] += 30 * SIGMA * rng.standard_normal(N_COLS)       # a BPM reading nonsense (x of BPM 2)
    else:
        m[:, 4] *= 1.05                                         # a steerer with the wrong calibration
    d = run(m, fit(m))
    if fault == "bpm":
        assert d.outlier_bpms == [f"{BPMS[2]}:x"] and d.outlier_steerers == []
    else:
        # the steerer; the BPMs that see it most may stand out as well
        assert d.outlier_steerers == [STEERERS[4]]
    assert d.error_scale > 2                                   # the weights no longer explain the residual


def test_plots_written(tmp_path):
    rng = np.random.default_rng(1)
    m = model(P_TRUE) + SIGMA * rng.standard_normal((N_ROWS, N_COLS))
    r = fit(m)
    d = run(m, r)
    assert LocoDiagnostics.load(d.save(tmp_path / "d.json")) == d
    res = LocoResult(facility="synthetic", groups=GROUPS, fitted_relative=r.params.tolist(), truth_relative=P_TRUE.tolist(),
                     bpm_gain=r.bpm_gain.tolist(), steerer_gain=r.steerer_gain.tolist(), chi2=r.chi2, lam=r.lam,
                     n_singular_values=r.n_sv)
    files = plots.diagnostics(res, RESPONSE.model_copy(update={"matrix": m.tolist()}), d, tmp_path / "plots")
    assert {f.name for f in files} == {"response_maps.png", "response_3d.png", "jacobian_sensitivity.png",
                                      "correlation.png", "residuals.png", "parameters.png"}
    assert all(f.stat().st_size > 5000 for f in files)
