"""BPM noise: read the orbit ``n_reads`` times with nothing changed, the
standard deviation of one reading per BPM and plane (a BpmNoise).

LOCO uses it as the weight of each BPM's rows (apps.loco.run); a BPM with no
noise at all (stuck) or far noisier than the others is worth a look.
"""
from __future__ import annotations

import asyncio
from typing import Dict, List, Sequence

import numpy as np

from ..core.models import BpmNoise
from ..facility.base import FacilitySetup
from .steerer_response import orbit_observables


async def measure(cs, setup: FacilitySetup, bpm_index: Sequence[int], *, n_reads: int = 20,
                  interval: float = 0.0) -> BpmNoise:
    if n_reads < 2:
        raise ValueError("BPM noise needs at least 2 reads")
    obs = orbit_observables(setup)
    idx = np.asarray(bpm_index)
    rows = []
    for k in range(n_reads):
        if k and interval:
            await asyncio.sleep(interval)
        x, y = [np.asarray(await cs.read(o))[idx] for o in obs]
        rows.append(np.concatenate([x, y]))
    r = np.asarray(rows)
    n = len(idx)
    mean, std = r.mean(axis=0), r.std(axis=0, ddof=1)
    return BpmNoise(facility=setup.name, control_system=setup.control_system, bpms=list(setup.bpms),
                    bpm_index=list(map(int, idx)), n_reads=n_reads, interval=interval,
                    mean_x=mean[:n].tolist(), mean_y=mean[n:].tolist(), std_x=std[:n].tolist(),
                    std_y=std[n:].tolist(), readings=r.tolist())


def suspicious(noise: BpmNoise, *, factor: float = 5.0) -> Dict[str, List[str]]:
    """BPMs (``name:plane``) with no noise at all, or more than ``factor``
    times the plane's median"""
    out = {"zero_noise": [], "noisy": []}
    for plane, std in (("x", noise.std_x), ("y", noise.std_y)):
        s = np.asarray(std, float)
        med = float(np.median(s[s > 0])) if np.any(s > 0) else 0.0
        for name, v in zip(noise.bpms, s):
            if v == 0:
                out["zero_noise"].append(f"{name}:{plane}")
            elif med and v > factor * med:
                out["noisy"].append(f"{name}:{plane}")
    return out
