"""LOCO plots, from the data models only (no lattice code): beta beating of
the fitted models per state, fitted vs injected per group, chi2 per
iteration; the data inspection of one fit (LocoDiagnostics): response
matrices (maps and 3D), the sensitivity of the BPMs to the groups, the
correlation of the fit parameters, residuals per BPM and steerer, parameters
with errors, dispersion. Needs matplotlib (optional dependency ``plot``)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

from ...core.models import LocoCampaign, LocoDiagnostics, LocoResult, OrbitResponse


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def beta_beat(states: Dict[str, LocoResult], out: Path, title: str = "") -> Path:
    """Fitted beta / design beta - 1 at the BPMs, per state (and the
    injected errors' beta beat, dashed, where known)."""
    plt = _plt()
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for ax, plane in zip(axes, ("x", "y")):
        for label, r in states.items():
            d = r.design_optics.array(f"beta_{plane}")
            s = r.design_optics.array("s")
            bb = r.fitted_optics.array(f"beta_{plane}") / d - 1
            line, = ax.plot(s, 100 * bb, "-", lw=1.2, label=f"{label}: fitted, rms {100 * bb.std():.3f} %")
            if r.truth_optics is not None:
                tb = r.truth_optics.array(f"beta_{plane}") / d - 1
                ax.plot(s, 100 * tb, "--", lw=0.9, color=line.get_color(), alpha=0.7,
                        label=f"{label}: injected, rms {100 * tb.std():.3f} %")
        ax.set_ylabel(f"Δβ{plane}/β{plane} [%]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2, loc="upper right")
    axes[-1].set_xlabel("s [m]")
    fig.suptitle(title or "beta beating at the BPMs (LOCO fitted models)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def fit_vs_truth(r: LocoResult, out: Path, title: str = "") -> Path:
    plt = _plt()
    p = np.asarray(r.fitted_relative)
    t = np.asarray(r.truth_relative) if r.truth_relative is not None else np.full_like(p, np.nan)
    kinds = [g.kind for g in r.groups]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for kind in sorted(set(kinds)):
        k = np.array([x == kind for x in kinds])
        a1.plot(t[k], p[k], "o", ms=4, label=f"{kind} ({k.sum()})")
    lim = np.nanmax(np.abs(np.concatenate([p, t]))) * 1.1
    a1.plot([-lim, lim], [-lim, lim], "k-", lw=0.6)
    a1.set_xlabel("injected"); a1.set_ylabel("fitted"); a1.legend(); a1.grid(alpha=0.3)
    a2.bar(range(len(p)), p - t, width=0.8)
    a2.set_xlabel("group"); a2.set_ylabel("fitted − injected"); a2.grid(alpha=0.3)
    a2.set_title(f"rms {np.nanstd(p - t):.2e}, max {np.nanmax(np.abs(p - t)):.2e}", fontsize=9)
    fig.suptitle(title or "LOCO: fitted vs injected")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def chi2(states: Dict[str, LocoResult], out: Path) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, r in states.items():
        ax.semilogy(range(len(r.chi2)), r.chi2, "o-", label=label)
    ax.set_xlabel("LM iteration"); ax.set_ylabel("χ² / N"); ax.grid(alpha=0.3, which="both"); ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def resolve(path: str, campaign_dir: Path) -> Path:
    """A campaign's file: relative to the campaign file, or an absolute path
    from where it was written (found again by its <state>/<file> ending)."""
    p = Path(path)
    for cand in (campaign_dir / p, p, campaign_dir / p.parent.name / p.name):
        if cand.exists():
            return cand
    raise FileNotFoundError(path)


def campaign(c: LocoCampaign, out_dir: Path, campaign_dir: Path) -> List[Path]:
    """All plots of a LocoCampaign into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    states = {s.label: LocoResult.load(resolve(s.result, campaign_dir)) for s in c.states}
    title = f"{c.facility}, {c.control_system}, groups by {c.groups}"
    files = [beta_beat(states, out_dir / "beta_beat.png", f"β beating, {title}"), chi2(states, out_dir / "chi2.png")]
    for label, r in states.items():
        if r.truth_relative is not None:
            files.append(fit_vs_truth(r, out_dir / f"fit_vs_injected_{label}.png", f"{label}: {title}"))
    return files


# --- data inspection of one fit ------------------------------------------------------

def _save(fig, out: Path) -> Path:
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return out


def response_maps(resp: OrbitResponse, d: LocoDiagnostics, out: Path) -> Path:
    """measured, fitted (G M(p) C) and residual (in sigma), BPMs x steerers"""
    plt = _plt()
    meas, fit = resp.matrix_array(), np.asarray(d.fitted_response)
    res_sigma = np.asarray(d.residual_rms_bpm)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    vmax = np.abs(meas).max()
    for ax, a, title in ((axes[0], meas, "measured"), (axes[1], fit, "fitted model")):
        im = ax.imshow(a, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
        ax.set_title(f"{title} [m / {resp.steerer_unit}]"); fig.colorbar(im, ax=ax)
    r = meas - fit
    rmax = np.abs(r).max() or 1
    im = axes[2].imshow(r, aspect="auto", cmap="RdBu_r", vmin=-rmax, vmax=rmax, interpolation="nearest")
    axes[2].set_title(f"measured - fitted (rms per BPM up to {res_sigma.max():.2g} sigma)"); fig.colorbar(im, ax=axes[2])
    n = len(resp.bpms)
    for ax in axes:
        ax.axhline(n - 0.5, color="k", lw=0.6)
        ax.set_xlabel("steerer"); ax.set_ylabel("BPM (x, then y)")
    return _save(fig, out)


def response_3d(resp: OrbitResponse, d: LocoDiagnostics, out: Path) -> Path:
    """the measured response and the residual as surfaces (BPM x steerer)"""
    plt = _plt()
    meas, fit = resp.matrix_array(), np.asarray(d.fitted_response)
    rows, cols = np.meshgrid(np.arange(meas.shape[0]), np.arange(meas.shape[1]), indexing="ij")
    fig = plt.figure(figsize=(14, 6))
    for k, (a, title) in enumerate(((meas, "measured response [m / unit]"), (meas - fit, "measured - fitted [m / unit]"))):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        ax.plot_surface(rows, cols, a, cmap="viridis", linewidth=0, antialiased=False, rstride=1, cstride=1)
        ax.set_xlabel("BPM row"); ax.set_ylabel("steerer"); ax.set_title(title)
    return _save(fig, out)


def sensitivity(d: LocoDiagnostics, out: Path) -> Path:
    """rms over the steerers of dM/dp: which BPMs see which group (log)"""
    plt = _plt()
    a = np.asarray(d.sensitivity)
    fig, ax = plt.subplots(figsize=(max(8, 0.18 * len(d.groups)), 6))
    im = ax.imshow(np.log10(np.where(a > 0, a, np.nan)), aspect="auto", cmap="magma", interpolation="nearest")
    ax.axhline(len(d.bpms) - 0.5, color="w", lw=0.6)
    ax.set_xticks(range(len(d.groups)))
    ax.set_xticklabels([k.split(":")[0] for k in d.groups], rotation=90, fontsize=6)
    ax.set_ylabel("BPM (x, then y)")
    ax.set_title(f"Jacobian: log10 rms over steerers of dM/dp [m / unit / unit p]  ({d.jacobian})", fontsize=9)
    fig.colorbar(im, ax=ax)
    return _save(fig, out)


def correlation(d: LocoDiagnostics, out: Path) -> Path:
    """correlation of the fit parameters (groups)"""
    plt = _plt()
    c = np.asarray(d.correlation)
    fig, ax = plt.subplots(figsize=(max(7, 0.16 * len(d.groups)), max(6, 0.16 * len(d.groups))))
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    labels = [k.split(":")[0] for k in d.groups]
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=6)
    top = ", ".join(f"{x.a.split(':')[0]}/{x.b.split(':')[0]} {x.rho:+.2f}" for x in d.strongest_correlations[:4])
    ax.set_title(f"correlation of the fit parameters; strongest: {top}", fontsize=9)
    fig.colorbar(im, ax=ax)
    return _save(fig, out)


def residuals(d: LocoDiagnostics, out: Path) -> Path:
    """residual rms per BPM (x, y) and per steerer, in sigma; outliers red"""
    plt = _plt()
    n = len(d.bpms)
    r = np.asarray(d.residual_rms_bpm)
    names = [f"{b}:x" for b in d.bpms] + [f"{b}:y" for b in d.bpms]
    out_b, out_s = set(d.outlier_bpms), set(d.outlier_steerers)
    fig, axes = plt.subplots(3, 1, figsize=(13, 9))
    for ax, sl, plane in ((axes[0], slice(0, n), "x"), (axes[1], slice(n, 2 * n), "y")):
        colors = ["tab:red" if nm in out_b else "tab:blue" for nm in names[sl]]
        ax.bar(range(n), r[sl], color=colors)
        ax.axhline(d.outlier_factor * np.median(r), color="k", ls="--", lw=0.7)
        ax.set_ylabel(f"rms {plane} [sigma]"); ax.grid(alpha=0.3)
        for k, nm in enumerate(names[sl]):
            if nm in out_b:
                ax.annotate(nm.split(":")[0], (k, r[sl][k]), fontsize=6, rotation=90, va="bottom", ha="center")
    rs = np.asarray(d.residual_rms_steerer)
    axes[2].bar(range(len(rs)), rs, color=["tab:red" if s in out_s else "tab:green" for s in d.steerers])
    axes[2].axhline(d.outlier_factor * np.median(rs), color="k", ls="--", lw=0.7)
    axes[2].set_ylabel("rms per steerer [sigma]"); axes[2].set_xlabel("steerer"); axes[2].grid(alpha=0.3)
    axes[0].set_title(f"residuals: chi2/N {d.chi2_per_n:.3g}; outliers (> {d.outlier_factor:g} x median): "
                      f"{len(d.outlier_bpms)} BPM planes, {len(d.outlier_steerers)} steerers", fontsize=9)
    return _save(fig, out)


def parameters(r: LocoResult, d: LocoDiagnostics, out: Path) -> Path:
    """fitted parameters with their errors (and the injected values, if known)"""
    plt = _plt()
    p = np.asarray(r.fitted_relative)
    e = np.asarray(d.parameter_error_scaled)
    fig, ax = plt.subplots(figsize=(max(9, 0.2 * len(p)), 4.5))
    x = np.arange(len(p))
    ax.errorbar(x, p, yerr=e, fmt="o", ms=3, capsize=2, label="fitted ± error (scaled)")
    if r.truth_relative is not None:
        ax.plot(x, r.truth_relative, "kx", ms=4, label="injected")
    ax.set_xticks(x); ax.set_xticklabels([k.split(":")[0] for k in d.groups], rotation=90, fontsize=6)
    ax.set_ylabel("p"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title(f"fit parameters; error scale sqrt(chi2/(N - n_free)) = {d.error_scale:.3g}", fontsize=9)
    return _save(fig, out)


def dispersion(d: LocoDiagnostics, out: Path) -> Path:
    plt = _plt()
    c = d.dispersion
    n = len(c.bpms)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for ax, sl, plane in ((axes[0], slice(0, n), "x"), (axes[1], slice(n, 2 * n), "y")):
        for vals, style, label in ((c.measured, "o", "measured"), (c.design, "-", "model, design"),
                                   (c.fitted, "--", "model, fitted")):
            ax.plot(np.asarray(vals)[sl], style, ms=3, lw=1, label=label)
        ax.set_ylabel(f"d{plane}/df [m/Hz]"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    axes[-1].set_xlabel("BPM")
    axes[0].set_title("dispersion: orbit change per Hz of RF", fontsize=9)
    return _save(fig, out)


def diagnostics(r: LocoResult, resp: OrbitResponse, d: LocoDiagnostics, out_dir: Path) -> List[Path]:
    """every inspection plot of one fit into out_dir"""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [response_maps(resp, d, out_dir / "response_maps.png"), response_3d(resp, d, out_dir / "response_3d.png"),
             sensitivity(d, out_dir / "jacobian_sensitivity.png"), correlation(d, out_dir / "correlation.png"),
             residuals(d, out_dir / "residuals.png"), parameters(r, d, out_dir / "parameters.png")]
    if d.dispersion is not None:
        files.append(dispersion(d, out_dir / "dispersion.png"))
    return files
