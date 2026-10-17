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
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Sequence

import numpy as np


@dataclass
class FitResult:
    params: np.ndarray
    bpm_gain: np.ndarray
    steerer_gain: np.ndarray
    chi2: List[float] = field(default_factory=list)
    lam: List[float] = field(default_factory=list)
    n_sv: List[int] = field(default_factory=list)


class Loco:
    """LOCO on fit parameters p (any number) + BPM gains + steerer gains.

    model_fn(p) -> M_model (n_rows x n_cols); the columns are the steerers
    (and, with dispersion, a last column scaled by ``dispersion_weight``).
    """

    def __init__(self, model_fn: Callable[[np.ndarray], np.ndarray], m_meas: np.ndarray,
                 sigma: float | np.ndarray = 1.0, fit_bpm_gain=True, fit_steerer_gain=True,
                 n_steerers: int | None = None, dp: float = 1e-4, sv_cut: float = 1e-9):
        self.model_fn = model_fn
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

    def unpack(self, x, n_p):
        p = x[:n_p]
        k = n_p
        g = np.ones(self.n_rows)
        c = np.ones(self.n_st)
        if self.fit_bpm_gain:
            g = 1 + x[k:k + self.n_rows]; k += self.n_rows
        if self.fit_steerer_gain:
            c = 1 + x[k:k + self.n_st]
        return p, g, c

    # --- LM ----------------------------------------------------------------------
    def fit(self, p0: np.ndarray, n_iter: int = 5, lam: float = 1e-3, log=print) -> FitResult:
        n_p = p0.size
        x = np.concatenate([p0, np.zeros(self.n_rows if self.fit_bpm_gain else 0),
                            np.zeros(self.n_st if self.fit_steerer_gain else 0)])
        p, g, c = self.unpack(x, n_p)
        m = self.model_fn(p)
        res = FitResult(p, g, c)
        chi = self.chi2(m, g, c)
        res.chi2.append(chi)
        log(f"  start: chi2 {chi:.6g}")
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
            while lam < 1e12:
                u, s, vt = np.linalg.svd(A + lam * np.diag(np.diag(A)))
                keep = s > self.sv_cut * s[0]
                step = vt[keep].T @ ((u[:, keep].T @ b) / s[keep]) / norm
                p_t, g_t, c_t = self.unpack(x + step, n_p)
                m_t = self.model_fn(p_t)
                chi_t = self.chi2(m_t, g_t, c_t)
                if chi_t < chi:                        # the same chi2 that the step minimises
                    x, p, g, c, m, chi = x + step, p_t, g_t, c_t, m_t, chi_t
                    lam /= 10
                    accepted = True
                    break
                lam *= 10
            res.chi2.append(chi); res.lam.append(lam); res.n_sv.append(int(keep.sum()))
            log(f"  iteration {it + 1}: chi2 {chi:.6g}  lambda {lam:.1e}  "
                f"singular values {keep.sum()}/{keep.size}{'' if accepted else '  (no step accepted)'}")
            if not accepted:
                break
        res.params, res.bpm_gain, res.steerer_gain = p, g, c
        return res
