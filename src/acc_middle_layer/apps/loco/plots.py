"""LOCO plots, from the data models only (no lattice code): beta beating of
the fitted models per state, fitted vs injected per group, chi2 per
iteration. Needs matplotlib (optional dependency ``plot``)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

from ...core.models import LocoCampaign, LocoResult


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
