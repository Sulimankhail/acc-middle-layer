"""LOCO stage 3 fit options, stages and gain switches on a synthetic problem
(a linear response model, no lattice): M(p) = M0 + sum_k p_k dM_k, measured
with BPM and steerer gains."""
import numpy as np
import pytest

from acc_middle_layer.apps.loco.fit import Loco
from acc_middle_layer.apps.loco.run import run_plan, stage_groups
from acc_middle_layer.core.models import FitOptions, FitStage, LocoFitPlan, ParameterGroup

N_ROWS, N_COLS, N_P = 12, 5, 3
rng = np.random.default_rng(7)
M0 = rng.standard_normal((N_ROWS, N_COLS))
DM = rng.standard_normal((N_P, N_ROWS, N_COLS))
P_TRUE = np.array([2e-3, -1e-3, 5e-4])
G_TRUE = 1 + 0.02 * rng.standard_normal(N_ROWS)
C_TRUE = 1 + 0.02 * rng.standard_normal(N_COLS)
GROUPS = [ParameterGroup(device=f"Q{k}", property="set_current", nominal=100.0, unit="A",
                         kind="supply" if k < 2 else "skew") for k in range(N_P)]


def model(p):
    return M0 + np.tensordot(p, DM, axes=1)


def measured(p=P_TRUE, g=G_TRUE, c=C_TRUE):
    return g[:, None] * model(p) * c[None, :]


def test_default_fit_recovers_everything():
    r = Loco(model, measured()).fit(np.zeros(N_P), FitOptions(max_iter=20), log=lambda *_: None)
    # BPM x steerer gains are degenerate in their product: compare the fitted response
    np.testing.assert_allclose(r.bpm_gain[:, None] * model(r.params) * r.steerer_gain[None, :], measured(), atol=1e-9)
    np.testing.assert_allclose(r.params, P_TRUE, atol=1e-6)


def test_gains_switched_off_stay_at_their_start():
    g0 = np.full(N_ROWS, 1.01)
    r = Loco(model, measured(), fit_bpm_gain=False, fit_steerer_gain=True).fit(
        np.zeros(N_P), FitOptions(max_iter=5), g0=g0, log=lambda *_: None)
    np.testing.assert_array_equal(r.bpm_gain, g0)
    assert not np.allclose(r.steerer_gain, 1)


def test_bounds_hold_and_are_reported():
    o = FitOptions(max_iter=10, group_bounds={})
    r = Loco(model, measured()).fit(np.zeros(N_P), o, bounds=[(-1e-3, 1e-3)] * N_P, log=lambda *_: None)
    assert np.all(np.abs(r.params) <= 1e-3 + 1e-15)
    assert 0 in r.at_bound                      # p_true[0] = 2e-3 is outside: stops on the bound
    assert r.params[0] == pytest.approx(1e-3)


@pytest.mark.parametrize("options, reason", [
    (FitOptions(max_iter=2), "max_iter"),
    (FitOptions(max_iter=50, ftol=1e-3), "ftol"),
    (FitOptions(max_iter=50, rtol=1e-2, atol=1e-6), "xtol"),
])
def test_termination(options, reason):
    # with noise chi2 has a floor: the improvement per step gets small, as on a measurement
    noisy = measured() + 1e-4 * np.random.default_rng(1).standard_normal((N_ROWS, N_COLS))
    r = Loco(model, noisy, sigma=1e-4).fit(np.zeros(N_P), options, log=lambda *_: None)
    assert r.termination == reason
    assert len(r.chi2) <= options.max_iter + 1


def test_stage_selection_by_key_and_kind():
    keys = [g.key for g in GROUPS]
    assert stage_groups(FitStage(name="a"), GROUPS) == [0, 1, 2]
    assert stage_groups(FitStage(name="b", kinds=["skew"]), GROUPS) == [2]
    assert stage_groups(FitStage(name="c", groups=keys[:2]), GROUPS) == [0, 1]
    with pytest.raises(ValueError):
        stage_groups(FitStage(name="d", groups=["NOPE:set_current"]), GROUPS)


def test_staged_plan_continues_from_the_stage_before():
    """gains only, then the quadrupoles with fixed gains, then everything"""
    plan = LocoFitPlan(stages=[
        FitStage(name="gains", groups=[], bpm_gain=True, steerer_gain=True, options=FitOptions(max_iter=3)),
        FitStage(name="quads", kinds=["supply"], bpm_gain=False, steerer_gain=False, options=FitOptions(max_iter=5)),
        FitStage(name="all", options=FitOptions(max_iter=20, ftol=1e-12)),
    ])
    p, g, c, stages = run_plan(model, measured(), 1.0, GROUPS, plan, log=lambda *_: None)
    assert [s.name for s in stages] == ["gains", "quads", "all"]
    assert stages[0].groups == [] and stages[1].groups == [GROUPS[0].key, GROUPS[1].key]
    # each stage starts where the one before ended
    for before, after in zip(stages, stages[1:]):
        assert after.chi2[0] == pytest.approx(before.chi2[-1])
    np.testing.assert_allclose(p, P_TRUE, atol=1e-6)
    assert stages[-1].chi2[-1] < 1e-12
    assert all(s.options == st.options for s, st in zip(stages, plan.stages))


def test_plan_round_trips_as_json(tmp_path):
    plan = LocoFitPlan(stages=[FitStage(name="quads", kinds=["supply"], steerer_gain=False,
                                        options=FitOptions(max_iter=4, bounds=[-0.01, 0.01], rtol=1e-4))])
    path = plan.save(tmp_path / "plan.json")
    assert LocoFitPlan.load(path) == plan
