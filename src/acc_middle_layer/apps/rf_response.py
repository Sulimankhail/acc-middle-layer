"""RF response: closed-orbit change per unit of the RF (dispersion), the
generic actuator response with the facility's RF device."""
from __future__ import annotations

from typing import Optional, Sequence

from ..core.models import Dispersion, MeasurementRun
from ..facility.base import FacilitySetup
from . import response
from .steerer_response import orbit_at_bpms, orbit_observables


async def measure(cs, setup: FacilitySetup, step: float, **kw) -> MeasurementRun:
    act = response.Actuator(setup.rf_device, setup.rf_property, step)
    return await response.measure(cs, [act], orbit_observables(setup), kind="rf_response",
                                  facility=setup.name, control_system=setup.control_system, **kw)


def analyse(run: MeasurementRun, setup: FacilitySetup, bpm_index: Sequence[int],
            run_file: Optional[str] = None) -> Dispersion:
    (dev,), (half,), (eta,) = response.central_differences(run, orbit_at_bpms(setup, bpm_index))
    return Dispersion(facility=setup.name, bpms=setup.bpms, bpm_index=list(map(int, bpm_index)),
                      rf_device=dev, rf_property=setup.rf_property, rf_unit=setup.rf_unit or "",
                      step=half, eta=eta.tolist(), run=run_file)
