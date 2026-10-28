"""LOCO stage 3: fit -- the parameter groups of groups.py (by supply, by
magnet, skew), the response model of model.GroupModel, the LM of fit.Loco;
the result as a LocoResult. Offline: call it outside an event loop.

A fit plan (``LocoFitPlan``) is a sequence of fits (``FitStage``), each with
its own groups, BPM / steerer gain switches and options (``FitOptions``);
each starts from the parameters and gains the one before ended with. Without
a plan: one stage, every group, both gains (``gains``), ``n_iter`` iterations.

Jacobian: a stage with ``options.jacobian = "fixed"`` reuses the parameter
derivatives of a ``LocoJacobian`` (given, checked against the measurement and
the groups; else computed once at p = 0 for every group) instead of
recomputing them at each iteration; ``jacobian_out`` saves it for later fits.

Weights: sigma of each response element = sigma of one reading of its BPM /
(sqrt(2) * the steerer's step) (the difference of two readings). One sigma for
every BPM (``bpm_sigma``), or measured per BPM and plane (``noise``, a
BpmNoise, apps.bpm_noise) with a floor of ``noise_floor`` times the plane's
median, so that a BPM that does not move at all cannot take over the fit.
"""
from __future__ import annotations

import time
from typing import List, Optional, Sequence

import at
import numpy as np

from ...core.models import (
    BpmNoise, FitOptions, FitStage, FitStageResult, LocoFitPlan, LocoJacobian, LocoResult, OrbitResponse,
    ParameterGroup,
)
from .. import bpm_noise
from ...facility.base import FacilitySetup
from .fit import Loco
from .model import GroupModel


def row_sigma(response: OrbitResponse, *, bpm_sigma: float, noise: Optional[BpmNoise] = None,
              noise_file: Optional[str] = None, noise_floor: float = 0.1):
    """(sigma of one reading per response row, description of the noise model)"""
    n_rows = 2 * len(response.bpms)
    if noise is None:
        return np.full(n_rows, bpm_sigma), {"source": "uniform", "bpm_m": bpm_sigma}
    if noise.bpms != response.bpms:
        raise ValueError("BPM noise measured for other BPMs than the response")
    s = noise.sigma_rows()
    info = {"source": f"measured per BPM: {noise_file or 'given'}", "n_reads": noise.n_reads,
            "floor": f"{noise_floor} x the plane's median", **bpm_noise.suspicious(noise)}
    if not np.any(s > 0):
        info.update(source=f"uniform (no BPM noise in {noise_file or 'the noise measurement'})", bpm_m=bpm_sigma)
        return np.full(n_rows, bpm_sigma), info
    n = len(response.bpms)
    out = s.copy()
    for plane, sl in (("x", slice(0, n)), ("y", slice(n, 2 * n))):
        part = s[sl]
        med = float(np.median(part[part > 0])) if np.any(part > 0) else bpm_sigma
        out[sl] = np.maximum(part, noise_floor * med)
        info[f"median_{plane}_m"] = med
    return out, info


def default_plan(n_iter: int = 6, gains: bool = True) -> LocoFitPlan:
    return LocoFitPlan(stages=[FitStage(name="all", bpm_gain=gains, steerer_gain=gains,
                                        options=FitOptions(max_iter=n_iter))])


def stage_groups(stage: FitStage, groups: Sequence[ParameterGroup]) -> List[int]:
    """indices of the groups a stage fits"""
    keys = [g.key for g in groups]
    if stage.groups is not None:
        unknown = sorted(set(stage.groups) - set(keys))
        if unknown:
            raise ValueError(f"stage {stage.name!r}: unknown groups {unknown[:5]}")
        chosen = set(stage.groups)
        idx = [k for k, key in enumerate(keys) if key in chosen]
    else:
        idx = list(range(len(groups)))
    if stage.kinds is not None:
        idx = [k for k in idx if groups[k].kind in stage.kinds]
    return idx


def stage_bounds(stage: FitStage, groups: Sequence[ParameterGroup], idx: Sequence[int]):
    o = stage.options
    if o.bounds is None and not o.group_bounds:
        return None
    unknown = sorted(set(o.group_bounds) - {g.key for g in groups})
    if unknown:
        raise ValueError(f"stage {stage.name!r}: bounds for unknown groups {unknown[:5]}")
    default = o.bounds or [-np.inf, np.inf]
    return [o.group_bounds.get(groups[k].key, default) for k in idx]


def compute_jacobian(model_fn, response: OrbitResponse, groups: Sequence[ParameterGroup], *, facility: str,
                     at_p=None, step: float = 1e-4, response_file: Optional[str] = None, log=print) -> LocoJacobian:
    """M(p) and dM/dp_k by central differences, for every group"""
    t0 = time.time()
    p = np.zeros(len(groups)) if at_p is None else np.asarray(at_p, float)
    derivatives = []
    for k in range(len(groups)):
        dp = np.zeros_like(p)
        dp[k] = step
        derivatives.append(((model_fn(p + dp) - model_fn(p - dp)) / (2 * step)).tolist())
        if (k + 1) % 10 == 0 or k + 1 == len(groups):
            log(f"  Jacobian: {k + 1}/{len(groups)} groups, {time.time() - t0:.0f} s")
    return LocoJacobian(facility=facility, response=response_file, bpms=response.bpms, steerers=response.steerers,
                        steps=response.steps, groups=list(groups), at=p.tolist(), step=step,
                        model_response=model_fn(p).tolist(), derivatives=derivatives, seconds=time.time() - t0)


def run_plan(model_fn, M, sigma, groups: Sequence[ParameterGroup], plan: LocoFitPlan, log=print,
             jacobian: Optional[LocoJacobian] = None, jacobian_source: str = ""):
    """(p, BPM gains, steerer gains, [FitStageResult]) after the plan's stages;
    ``jacobian``: the fixed parameter derivatives for the stages that use them"""
    n_rows, n_cols = M.shape
    p = np.zeros(len(groups))
    g, c = np.ones(n_rows), np.ones(n_cols)
    results = []
    for stage in plan.stages:
        idx = stage_groups(stage, groups)
        if not idx and not (stage.bpm_gain or stage.steerer_gain):
            raise ValueError(f"stage {stage.name!r} fits nothing")
        log(f"stage {stage.name}: {len(idx)} groups, BPM gains {'on' if stage.bpm_gain else 'off'}, "
            f"steerer gains {'on' if stage.steerer_gain else 'off'}")
        base = p.copy()

        def sub_model(q, base=base, idx=idx):
            full = base.copy()
            full[idx] = q
            return model_fn(full)

        fixed = stage.options.jacobian == "fixed"
        if stage.options.jacobian not in ("fixed", "recompute"):
            raise ValueError(f"stage {stage.name!r}: jacobian {stage.options.jacobian!r}, expected fixed or recompute")
        if fixed and jacobian is None:
            raise ValueError(f"stage {stage.name!r}: a fixed Jacobian, but none given")
        derivatives = jacobian.derivative_arrays([groups[k].key for k in idx]) if fixed else None
        loco = Loco(sub_model, M, sigma=sigma, fit_bpm_gain=stage.bpm_gain, fit_steerer_gain=stage.steerer_gain,
                    param_derivatives=derivatives)
        t0 = time.time()
        r = loco.fit(p[idx], stage.options, g0=g, c0=c, bounds=stage_bounds(stage, groups, idx), log=log)
        p[idx] = r.params
        g, c = r.bpm_gain, r.steerer_gain
        results.append(FitStageResult(
            name=stage.name, groups=[groups[k].key for k in idx], bpm_gain=stage.bpm_gain,
            steerer_gain=stage.steerer_gain, options=stage.options, chi2=r.chi2, lam=r.lam,
            n_singular_values=r.n_sv, termination=r.termination,
            at_bound=[groups[idx[k]].key for k in r.at_bound],
            jacobian=jacobian_source if fixed else "recomputed per iteration", seconds=time.time() - t0))
    return p, g, c, results


def fit(response: OrbitResponse, setup: FacilitySetup, ring: at.Lattice, lm, ts, *,
        groups: Sequence[dict], truth: Optional[Sequence[float]] = None,
        bpm_sigma: float = 1e-6, n_iter: int = 6, gains: bool = True, log=print,
        response_file: Optional[str] = None, plan: Optional[LocoFitPlan] = None,
        jacobian: Optional[LocoJacobian] = None, jacobian_file: Optional[str] = None,
        jacobian_out: Optional[str] = None, noise: Optional[BpmNoise] = None, noise_file: Optional[str] = None,
        noise_floor: float = 0.1) -> LocoResult:
    """jacobian / jacobian_file: a LocoJacobian for the stages with a fixed
    Jacobian; jacobian_out: save the one computed (or given) there"""
    model = GroupModel(ring, lm, ts, setup, response, groups)
    M = response.matrix_array()
    steps = np.asarray(response.steps)
    rel = lambda A: float(np.abs(A - M).max() / np.abs(M).max())  # noqa: E731
    check = {"design_vs_measured": rel(model.matrix(np.zeros(len(groups))))}
    if truth is not None:
        check["model_at_truth_vs_measured"] = rel(model.matrix(np.asarray(truth)))
    log(f"model check: {check}")
    if noise is None and noise_file:
        noise = BpmNoise.load(noise_file)
    rows, sigma_info = row_sigma(response, bpm_sigma=bpm_sigma, noise=noise, noise_file=noise_file,
                                 noise_floor=noise_floor)
    sigma = rows[:, None] / (np.sqrt(2) * steps)[None, :]  # +-step difference of two noisy orbits
    log(f"weights: {sigma_info['source']}" + (f"; suspicious BPMs {sigma_info.get('zero_noise', [])[:5]} "
                                              f"{sigma_info.get('noisy', [])[:5]}"
                                              if sigma_info.get("zero_noise") or sigma_info.get("noisy") else ""))
    plan = plan or default_plan(n_iter, gains)
    t0 = time.time()
    source = ""
    if jacobian is None and jacobian_file:
        jacobian = LocoJacobian.load(jacobian_file)
    if jacobian is not None:
        jacobian.check_compatible(response, model.groups)
        source = f"fixed: {jacobian_file or 'given'} (at p = {'0' if not any(jacobian.at) else 'p0'})"
        log(f"Jacobian: {source}, {len(jacobian.groups)} groups")
    elif jacobian_out or any(st.options.jacobian == "fixed" for st in plan.stages):
        step = next((st.options.jacobian_step for st in plan.stages if st.options.jacobian == "fixed"), 1e-4)
        log(f"Jacobian: computing for {len(model.groups)} groups at p = 0")
        jacobian = compute_jacobian(model.matrix, response, model.groups, facility=setup.name, step=step,
                                    response_file=response_file, log=log)
        source = f"fixed: computed at p = 0 in {jacobian.seconds:.0f} s"
    if jacobian_out and jacobian is not None:
        jacobian.save(jacobian_out)
        source += f", saved {jacobian_out}"
        log(f"Jacobian saved: {jacobian_out}")
    p, g, c, stages = run_plan(model.matrix, M, sigma, model.groups, plan, log=log, jacobian=jacobian,
                               jacobian_source=source)
    zeros = np.zeros(len(groups))
    optics = dict(design_optics=model.optics(zeros), fitted_optics=model.optics(p),
                  truth_optics=None if truth is None else model.optics(np.asarray(truth, float)))
    # chi2 / lam / singular values over all stages: the first stage's start, then every iteration
    chi2 = stages[0].chi2[:1] + [x for st in stages for x in st.chi2[1:]]
    return LocoResult(**optics,
        facility=setup.name, response=response_file, groups=model.groups,
        fitted_relative=p.tolist(), truth_relative=None if truth is None else list(map(float, truth)),
        bpm_gain=g.tolist(), steerer_gain=c.tolist(), chi2=chi2,
        lam=[x for st in stages for x in st.lam], n_singular_values=[x for st in stages for x in st.n_singular_values],
        sigma=dict(sigma_info, per_column="bpm / (sqrt(2) step)", rows_m=rows.tolist()), model_check=check,
        stages=stages,
        settings={"plan": plan.model_dump(), "fit_seconds": time.time() - t0})
