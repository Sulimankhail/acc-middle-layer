"""LOCO Jacobian saved, loaded and reused (a fixed Jacobian) on the synthetic
problem of test_loco_fit_options: the same result with far fewer model
evaluations; a Jacobian over more groups than a stage fits; mismatches are
refused."""
import numpy as np
import pytest

from acc_middle_layer.apps.loco.run import compute_jacobian, run_plan
from acc_middle_layer.core.models import FitOptions, FitStage, LocoFitPlan, LocoJacobian, OrbitResponse

from test_loco_fit_options import GROUPS, N_COLS, N_ROWS, P_TRUE, measured, model

RESPONSE = OrbitResponse(facility="synthetic", bpms=[f"B{i}" for i in range(N_ROWS // 2)], bpm_index=list(range(N_ROWS // 2)),
                         steerers=[f"S{j}" for j in range(N_COLS)], steerer_property="set_current", steerer_unit="A",
                         steps=[0.1] * N_COLS, matrix=measured().tolist())


class Counting:
    def __init__(self):
        self.n = 0

    def __call__(self, p):
        self.n += 1
        return model(p)


def jacobian():
    return compute_jacobian(model, RESPONSE, GROUPS, facility="synthetic", log=lambda *_: None)


def test_fixed_jacobian_gives_the_same_result_with_fewer_model_evaluations():
    results = {}
    for mode in ("recompute", "fixed"):
        f = Counting()
        plan = LocoFitPlan(stages=[FitStage(name="all", options=FitOptions(max_iter=10, jacobian=mode))])
        p, g, c, stages = run_plan(f, measured(), 1.0, GROUPS, plan, log=lambda *_: None,
                                   jacobian=jacobian() if mode == "fixed" else None, jacobian_source="test")
        results[mode] = (p, f.n, stages[0])
    np.testing.assert_allclose(results["fixed"][0], P_TRUE, atol=1e-6)
    np.testing.assert_allclose(results["fixed"][0], results["recompute"][0], atol=1e-6)
    assert results["fixed"][1] < results["recompute"][1] / 2
    assert results["fixed"][2].jacobian == "test"
    assert results["recompute"][2].jacobian == "recomputed per iteration"


def test_save_load_gz_and_select_columns(tmp_path):
    j = jacobian()
    for name in ("jacobian.json", "jacobian.json.gz"):
        assert LocoJacobian.load(j.save(tmp_path / name)) == j
    keys = [g.key for g in GROUPS]
    np.testing.assert_allclose(j.derivative_arrays([keys[2], keys[0]]), np.asarray(j.derivatives)[[2, 0]])
    np.testing.assert_allclose(j.model_response, model(np.zeros(len(GROUPS))))


def test_a_stage_uses_part_of_a_larger_jacobian():
    plan = LocoFitPlan(stages=[FitStage(name="supplies", kinds=["supply"], options=FitOptions(max_iter=10, jacobian="fixed"))])
    m = measured(p=np.array([P_TRUE[0], P_TRUE[1], 0.0]))     # the third group not perturbed
    p, *_ = run_plan(model, m, 1.0, GROUPS, plan, log=lambda *_: None, jacobian=jacobian())
    np.testing.assert_allclose(p[:2], P_TRUE[:2], atol=1e-6)
    assert p[2] == 0


def test_a_fixed_stage_needs_a_jacobian():
    plan = LocoFitPlan(stages=[FitStage(name="all", options=FitOptions(jacobian="fixed"))])
    with pytest.raises(ValueError, match="fixed Jacobian"):
        run_plan(model, measured(), 1.0, GROUPS, plan, log=lambda *_: None)


def test_mismatches_are_refused():
    j = jacobian()
    j.check_compatible(RESPONSE, GROUPS)
    other_steps = RESPONSE.model_copy(update={"steps": [0.2] * N_COLS})
    with pytest.raises(ValueError, match="steps"):
        j.check_compatible(other_steps, GROUPS)
    moved = [g.model_copy(update={"nominal": g.nominal * 1.01}) if k == 0 else g for k, g in enumerate(GROUPS)]
    with pytest.raises(ValueError, match="nominal"):
        j.check_compatible(RESPONSE, moved)
    with pytest.raises(ValueError, match="no derivatives"):
        j.derivative_arrays(["NOPE:set_current"])
