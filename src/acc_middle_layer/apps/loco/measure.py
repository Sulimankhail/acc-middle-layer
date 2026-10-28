"""LOCO stage 1: the measurement, from the smaller apps -- BPM noise
(apps.bpm_noise, if asked: the fit's weights), steerer response
(apps.steerer_response) and, if asked, RF response (apps.rf_response). Each
is saved as its own model; a LocoMeasurement refers to them."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from ...core.models import LocoMeasurement
from ...facility.base import FacilitySetup
from .. import bpm_noise, rf_response, steerer_response


async def measure(cs, setup: FacilitySetup, ts, bpm_index: Sequence[int], out: Path, *,
                  kick: float = 2e-5, rf_step: Optional[float] = None, noise_reads: int = 0,
                  noise_interval: float = 0.0, notes=None, **kw) -> LocoMeasurement:
    out.mkdir(parents=True, exist_ok=True)
    noise_file = None
    if noise_reads:
        noise = await bpm_noise.measure(cs, setup, bpm_index, n_reads=noise_reads, interval=noise_interval)
        noise_file = noise.save(out / "bpm_noise.json")
    steps = steerer_response.steps_for_kick(setup, ts, kick)
    run = await steerer_response.measure(cs, setup, steps, metadata=dict(kick_rad=kick), **kw)
    run_file = run.save(out / "steerer_response_run.json")
    resp_file = steerer_response.analyse(run, setup, bpm_index, run_file=str(run_file)).save(
        out / "orbit_response.json")
    disp_file = None
    if rf_step:
        rf_run = await rf_response.measure(cs, setup, rf_step, **kw)
        rf_run_file = rf_run.save(out / "rf_response_run.json")
        disp_file = rf_response.analyse(rf_run, setup, bpm_index, run_file=str(rf_run_file)).save(
            out / "dispersion.json")
    m = LocoMeasurement(facility=setup.name, orbit_response=str(resp_file),
                        dispersion=None if disp_file is None else str(disp_file),
                        bpm_noise=None if noise_file is None else str(noise_file), kick_rad=kick,
                        notes=dict(notes or {}))
    m.save(out / "loco_measurement.json")
    return m
