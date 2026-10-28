"""LOCO data inspection (LOCO review of 9 December 2025: "data inspections",
identifying malfunctioning devices and an incomplete model): after a fit,

* residuals per BPM (each plane) and per steerer, in sigma of the fit's
  weights and in m; the ones far above the median are listed;
* parameter errors and their correlation, from (J^T J)^-1 at the fitted
  point (J with the same weights and the gains as the fit; SVD, the small
  singular values -- the BPM x steerer gain product -- cut);
* the sensitivity of each BPM to each group (rms over the steerers of dM/dp);
* dispersion: measured vs the model at design and with the fit.

``diagnose`` works on arrays (no lattice); ``from_result`` rebuilds the
facility model of a LocoResult and calls it. Plots: plots.diagnostics.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import numpy as np

from ...core.models import (
    Correlation, Dispersion, DispersionComparison, LocoDiagnostics, LocoJacobian, LocoResult, OrbitResponse,
)
from .fit import Loco

HZ = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6}


def _outliers(values: np.ndarray, names: Sequence[str], factor: float) -> List[str]:
    med = float(np.median(values))
    return [n for n, v in zip(names, values) if med > 0 and v > factor * med]


def diagnose(model_fn: Callable[[np.ndarray], np.ndarray], measured: np.ndarray, sigma: np.ndarray,
             p: np.ndarray, g: np.ndarray, c: np.ndarray, *, bpms: Sequence[str], steerers: Sequence[str],
             groups: Sequence[str], facility: str, param_derivatives: Optional[np.ndarray] = None,
             jacobian_step: float = 1e-4, sv_cut: float = 1e-9, outlier_factor: float = 3.0,
             n_strongest: int = 10, jacobian_source: str = "", fit_bpm_gain: bool = True,
             fit_steerer_gain: bool = True, **refs) -> LocoDiagnostics:
    """Diagnostics of a fit: p, g, c the fitted parameters and gains; sigma
    as the fit used it (rows x columns); the gains in the errors as the fit
    had them (fit_bpm_gain, fit_steerer_gain)"""
    p, g, c = (np.asarray(x, float) for x in (p, g, c))
    measured = np.asarray(measured, float)
    sigma = np.broadcast_to(np.asarray(sigma, float), measured.shape)
    n_rows, n_cols = measured.shape
    if param_derivatives is None:
        param_derivatives = np.array([(model_fn(p + dp) - model_fn(p - dp)) / (2 * jacobian_step)
                                      for dp in np.eye(p.size) * jacobian_step]).reshape(p.size, n_rows, n_cols)
        jacobian_source = jacobian_source or f"central differences at the fitted point (step {jacobian_step})"
    loco = Loco(model_fn, measured, sigma=sigma, param_derivatives=param_derivatives,
                fit_bpm_gain=fit_bpm_gain, fit_steerer_gain=fit_steerer_gain)
    m = model_fn(p)
    fitted = loco.fitted(m, g, c)
    res = (measured - fitted) / sigma
    names = [f"{b}:x" for b in bpms] + [f"{b}:y" for b in bpms]
    rms_row = np.sqrt(np.mean(res ** 2, axis=1))
    rms_col = np.sqrt(np.mean(res ** 2, axis=0))

    J = loco.jacobian(p, m, g, c)                       # rows: data, columns: p, BPM gains, steerer gains
    norm = np.linalg.norm(J, axis=0)
    norm[norm == 0] = 1
    u, s, vt = np.linalg.svd(J / norm, full_matrices=False)
    keep = s > sv_cut * s[0]
    cov = (vt[keep].T / s[keep] ** 2) @ vt[keep] / np.outer(norm, norm)
    n_free = int(keep.sum())
    n_data = res.size
    chi2 = float(np.sum(res ** 2))
    scale = float(np.sqrt(chi2 / max(n_data - n_free, 1)))
    err = np.sqrt(np.clip(np.diag(cov), 0, None))
    n_p = p.size
    e_p = err[:n_p]
    corr = cov[:n_p, :n_p] / np.outer(np.where(e_p > 0, e_p, 1), np.where(e_p > 0, e_p, 1))
    np.fill_diagonal(corr, 1.0)
    iu = np.triu_indices(n_p, 1)
    order = np.argsort(-np.abs(corr[iu]))[:n_strongest]
    strongest = [Correlation(a=groups[iu[0][k]], b=groups[iu[1][k]], rho=float(corr[iu][k])) for k in order]
    sensitivity = np.sqrt(np.mean(param_derivatives ** 2, axis=2)).T        # [row][group]
    return LocoDiagnostics(
        facility=facility, bpms=list(bpms), steerers=list(steerers), groups=list(groups), n_data=n_data,
        n_free=n_free, chi2_per_n=chi2 / n_data, error_scale=scale, fitted_response=fitted.tolist(),
        residual_rms_bpm=rms_row.tolist(),
        residual_rms_bpm_m=np.sqrt(np.mean((measured - fitted) ** 2, axis=1)).tolist(),
        residual_rms_steerer=rms_col.tolist(), outlier_bpms=_outliers(rms_row, names, outlier_factor),
        outlier_steerers=_outliers(rms_col, steerers, outlier_factor), outlier_factor=outlier_factor,
        parameter_error=e_p.tolist(), parameter_error_scaled=(scale * e_p).tolist(),
        bpm_gain_error=err[n_p:n_p + n_rows].tolist() if fit_bpm_gain else [],
        steerer_gain_error=err[n_p + (n_rows if fit_bpm_gain else 0):].tolist() if fit_steerer_gain else [],
        correlation=corr.tolist(), strongest_correlations=strongest, sensitivity=sensitivity.tolist(),
        jacobian=jacobian_source, **refs)


def from_result(result: LocoResult, response: OrbitResponse, setup, ring, lm, ts, *,
                dispersion: Optional[Dispersion] = None, jacobian: Optional[LocoJacobian] = None,
                result_file: Optional[str] = None, response_file: Optional[str] = None,
                outlier_factor: float = 3.0, log=print) -> LocoDiagnostics:
    """Diagnostics of a LocoResult: its facility model rebuilt (GroupModel),
    the weights the fit used (``result.sigma['rows_m']``)"""
    from .model import GroupModel

    specs = [g.model_dump(exclude={"nominal"}) for g in result.groups]
    model = GroupModel(ring, lm, ts, setup, response, specs)
    rows = np.asarray(result.sigma.get("rows_m") or np.full(2 * len(response.bpms), result.sigma.get("bpm_m", 1e-6)))
    sigma = rows[:, None] / (np.sqrt(2) * np.asarray(response.steps))[None, :]
    keys = [g.key for g in model.groups]
    derivatives, source = None, ""
    if jacobian is not None:
        jacobian.check_compatible(response, model.groups)
        derivatives, source = jacobian.derivative_arrays(keys), "LocoJacobian (at p = 0)"
    log(f"diagnostics: {len(keys)} groups, Jacobian {source or 'at the fitted point'}")
    d = diagnose(model.matrix, response.matrix_array(), sigma, np.asarray(result.fitted_relative),
                 np.asarray(result.bpm_gain), np.asarray(result.steerer_gain), bpms=response.bpms,
                 steerers=response.steerers, groups=keys, facility=result.facility, param_derivatives=derivatives,
                 jacobian_source=source, outlier_factor=outlier_factor, result=result_file, response=response_file,
                 fit_bpm_gain=any(st.bpm_gain for st in result.stages) if result.stages else True,
                 fit_steerer_gain=any(st.steerer_gain for st in result.stages) if result.stages else True)
    if dispersion is not None:
        if dispersion.bpms != response.bpms:
            raise ValueError("dispersion measured at other BPMs than the response")
        per_hz = np.asarray(dispersion.eta, float) / HZ[dispersion.rf_unit or "Hz"]
        g = np.asarray(result.bpm_gain)
        model.reset()
        design = model.orm.dispersion(model.cs.ring, 1.0)
        model.reset()
        model.put({(gr.device, gr.property): gr.value(e) for gr, e in zip(model.groups, result.fitted_relative)})
        fitted = g * model.orm.dispersion(model.cs.ring, 1.0)
        d.dispersion = DispersionComparison(bpms=response.bpms, measured=per_hz.tolist(), design=design.tolist(),
                                            fitted=fitted.tolist())
    return d
