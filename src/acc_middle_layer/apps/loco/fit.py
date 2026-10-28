"""LOCO fit (J. Safranek, NIM A388 (1997) 27; as MML's loco.m).

LOCO stage 3 core, generic in the parameters.

Model:  M_fit = G . M_model(p) . C
  * M_model(p): orbit response with fit parameters p (model.OrmModel);
  * G = diag(BPM gains), C = diag(steerer gains).

Levenberg-Marquardt on chi2 = sum(((M_meas - M_fit) / sigma)^2), solved by
SVD of the column-normalised normal matrix with small singular values cut
(the BPM x steerer gain product is degenerate). **One chi2 for the step and
for the acceptance test** -- loco.m solves the step with the weighted
dispersion but accepts LM steps by an unweighted one, which stalls by-supply
fits (dt4acc_agent scripts/mml_oracle/LOCO.md).

Options (``FitOptions``): iterations, lambda (start, factors), stopping on
chi2 (ftol) or step size (rtol, atol), the singular value cut, the Jacobian
step, bounds on p (a trial step is projected onto them). BPM and steerer
gains are switched separately; switched off, they stay at their start values
(``g0``, ``c0``), so a fit can continue from an earlier one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np

from ...core.models import FitOptions


@dataclass
class FitResult:
    params: np.ndarray
    bpm_gain: np.ndarray
    steerer_gain: np.ndarray
    chi2: List[float] = field(default_factory=list)
    lam: List[float] = field(default_factory=list)
    n_sv: List[int] = field(default_factory=list)
    termination: str = "max_iter"
    at_bound: List[int] = field(default_factory=list)    # indices into p


class Loco:
    """LOCO on fit parameters p (any number) + BPM gains + steerer gains.

    model_fn(p) -> M_model (n_rows x n_cols); the columns are the steerers
    (and, with dispersion, a last column scaled by ``dispersion_weight``).
    """

    def __init__(self, model_fn: Callable[[np.ndarray], np.ndarray], m_meas: np.ndarray,
                 sigma: float | np.ndarray = 1.0, fit_bpm_gain=True, fit_steerer_gain=True,
                 n_steerers: int | None = None, dp: float = 1e-4, sv_cut: float = 1e-9,
                 param_derivatives: Optional[np.ndarray] = None):
        """param_derivatives: dM/dp (n_p, rows, columns), fixed; None: central
        differences of model_fn at every iteration"""
        self.model_fn = model_fn
        self.param_derivatives = None if param_derivatives is None else np.asarray(param_derivatives, float)
        self.m_meas = np.asarray(m_meas)
        self.sigma = sigma
        self.fit_bpm_gain, self.fit_steerer_gain = fit_bpm_gain, fit_steerer_gain
        self.n_rows, self.n_cols = self.m_meas.shape
        self.n_st = self.n_cols if n_steerers is None else n_steerers   # gains only on steerer columns
        self.dp, self.sv_cut = dp, sv_cut

    # --- chi2 ----------------------------------------------------------------
    def fitted(self, m_model, g, c):
        cc = np.ones(self.n_cols)
        cc[:self.n_st] = c
        return g[:, None] * m_model * cc[None, :]

    def residual(self, m_model, g, c):
        return ((self.m_meas - self.fitted(m_model, g, c)) / self.sigma).ravel()

    def chi2(self, m_model, g, c):
        r = self.residual(m_model, g, c)
        return float(r @ r) / r.size

    # --- Jacobian --------------------------------------------------------------
    def jacobian(self, p, m_model, g, c):
        cc = np.ones(self.n_cols)
        cc[:self.n_st] = c
        cols = []
        for k in range(p.size):
            if self.param_derivatives is not None:
                dm = self.param_derivatives[k]
            else:
                dp = np.zeros_like(p)
                dp[k] = self.dp
                dm = (self.model_fn(p + dp) - self.model_fn(p - dp)) / (2 * self.dp)
            cols.append((g[:, None] * dm * cc[None, :] / self.sigma).ravel())
        if self.fit_bpm_gain:
            for i in range(self.n_rows):
                d = np.zeros_like(m_model)
                d[i, :] = m_model[i, :] * cc
                cols.append((d / self.sigma).ravel())
        if self.fit_steerer_gain:
            for j in range(self.n_st):
                d = np.zeros_like(m_model)
                d[:, j] = g * m_model[:, j]
                cols.append((d / self.sigma).ravel())
        return np.array(cols).T

    def unpack(self, x, n_p, g0=None, c0=None):
        """(p, BPM gains, steerer gains); gains as offsets on g0 / c0 (default 1)"""
        p = x[:n_p]
        k = n_p
        g = np.ones(self.n_rows) if g0 is None else np.asarray(g0, float)
        c = np.ones(self.n_st) if c0 is None else np.asarray(c0, float)
        if self.fit_bpm_gain:
            g = g + x[k:k + self.n_rows]; k += self.n_rows
        if self.fit_steerer_gain:
            c = c + x[k:k + self.n_st]
        return p, g, c

    @staticmethod
    def project(x, lower, upper):
        """x with its first len(lower) components (the p) clipped to the bounds"""
        if lower is None:
            return x
        x = x.copy()
        n = len(lower)
        x[:n] = np.clip(x[:n], lower, upper)
        return x

    # --- LM ----------------------------------------------------------------------
    def fit(self, p0: np.ndarray, options: Optional[FitOptions] = None, *, g0=None, c0=None,
            bounds: Optional[Sequence[Sequence[float]]] = None, n_iter: Optional[int] = None,
            lam: Optional[float] = None, log=print) -> FitResult:
        """Fit p (start p0) and the gains switched on (start g0, c0; default 1).

        bounds: (lower, upper) per p, or None. ``n_iter`` / ``lam`` override
        the options' max_iter / lam0 (as before the options existed)."""
        o = options or FitOptions()
        n_iter = o.max_iter if n_iter is None else n_iter
        lam = o.lam0 if lam is None else lam
        self.dp, self.sv_cut = o.jacobian_step, o.sv_cut
        p0 = np.asarray(p0, float)
        n_p = p0.size
        lower = upper = None
        if bounds is not None:
            lower, upper = (np.asarray(b, float) for b in zip(*bounds)) if n_p else (np.zeros(0), np.zeros(0))
        x = np.concatenate([p0, np.zeros(self.n_rows if self.fit_bpm_gain else 0),
                            np.zeros(self.n_st if self.fit_steerer_gain else 0)])
        x = self.project(x, lower, upper)
        p, g, c = self.unpack(x, n_p, g0, c0)
        m = self.model_fn(p)
        res = FitResult(p, g, c)
        chi = self.chi2(m, g, c)
        res.chi2.append(chi)
        log(f"  start: chi2 {chi:.6g}")
        if x.size == 0:
            res.termination = "nothing_to_fit"
            return res
        for it in range(n_iter):
            J = self.jacobian(p, m, g, c)
            r = self.residual(m, g, c)
            # column normalisation (as loco.m), then SVD of the normal matrix
            norm = np.linalg.norm(J, axis=0)
            norm[norm == 0] = 1
            Jn = J / norm
            A = Jn.T @ Jn
            b = Jn.T @ r
            accepted = False
            while lam < o.lam_max:
                u, s, vt = np.linalg.svd(A + lam * np.diag(np.diag(A)))
                keep = s > self.sv_cut * s[0]
                step = vt[keep].T @ ((u[:, keep].T @ b) / s[keep]) / norm
                x_t = self.project(x + step, lower, upper)
                p_t, g_t, c_t = self.unpack(x_t, n_p, g0, c0)
                m_t = self.model_fn(p_t)
                chi_t = self.chi2(m_t, g_t, c_t)
                if chi_t < chi:                        # the same chi2 that the step minimises
                    taken = x_t - x
                    small_step = bool((o.rtol or o.atol) and np.all(np.abs(taken) <= o.atol + o.rtol * np.abs(x)))
                    small_gain = bool(o.ftol and (chi - chi_t) <= o.ftol * chi)
                    x, p, g, c, m, chi = x_t, p_t, g_t, c_t, m_t, chi_t
                    lam /= o.lam_down
                    accepted = True
                    break
                lam *= o.lam_up
            res.chi2.append(chi); res.lam.append(lam); res.n_sv.append(int(keep.sum()))
            log(f"  iteration {it + 1}: chi2 {chi:.6g}  lambda {lam:.1e}  "
                f"singular values {keep.sum()}/{keep.size}{'' if accepted else '  (no step accepted)'}")
            if not accepted:
                res.termination = "no_step_accepted"
                break
            if small_gain:
                res.termination = "ftol"
                break
            if small_step:
                res.termination = "xtol"
                break
        if lower is not None:
            res.at_bound = [int(k) for k in np.flatnonzero((p <= lower) | (p >= upper))]
        res.params, res.bpm_gain, res.steerer_gain = p, g, c
        return res
