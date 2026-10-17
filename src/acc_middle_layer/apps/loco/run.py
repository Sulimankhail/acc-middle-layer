"""LOCO stage 3: fit -- the parameter groups of groups.py (by supply, by
magnet, skew), the response model of model.GroupModel, the LM of fit.Loco;
the result as a LocoResult. Offline: call it outside an event loop."""
from __future__ import annotations

import time
from typing import List, Optional, Sequence

import at
import numpy as np

from ...core.models import LocoResult, OrbitResponse
from ...facility.base import FacilitySetup
from .fit import Loco
from .model import GroupModel


def fit(response: OrbitResponse, setup: FacilitySetup, ring: at.Lattice, lm, ts, *,
        groups: Sequence[dict], truth: Optional[Sequence[float]] = None,
        bpm_sigma: float = 1e-6, n_iter: int = 6, gains: bool = True, log=print,
        response_file: Optional[str] = None) -> LocoResult:
    model = GroupModel(ring, lm, ts, setup, response, groups)
    M = response.matrix_array()
    steps = np.asarray(response.steps)
    rel = lambda A: float(np.abs(A - M).max() / np.abs(M).max())  # noqa: E731
    check = {"design_vs_measured": rel(model.matrix(np.zeros(len(groups))))}
    if truth is not None:
        check["model_at_truth_vs_measured"] = rel(model.matrix(np.asarray(truth)))
    log(f"model check: {check}")
    sigma = bpm_sigma / (np.sqrt(2) * steps)[None, :]      # +-step difference of two noisy orbits
    loco = Loco(model.matrix, M, sigma=sigma, fit_bpm_gain=gains, fit_steerer_gain=gains)
    t0 = time.time()
    r = loco.fit(np.zeros(len(groups)), n_iter=n_iter, log=log)
    zeros = np.zeros(len(groups))
    optics = dict(design_optics=model.optics(zeros), fitted_optics=model.optics(r.params),
                  truth_optics=None if truth is None else model.optics(np.asarray(truth, float)))
    return LocoResult(**optics,
        facility=setup.name, response=response_file, groups=model.groups,
        fitted_relative=r.params.tolist(), truth_relative=None if truth is None else list(map(float, truth)),
        bpm_gain=r.bpm_gain.tolist(), steerer_gain=r.steerer_gain.tolist(), chi2=r.chi2, lam=r.lam,
        n_singular_values=r.n_sv, sigma={"bpm_m": bpm_sigma, "per_column": "bpm / (sqrt(2) step)"},
        model_check=check, settings={"n_iter": n_iter, "gains": gains, "fit_seconds": time.time() - t0})
