"""Steerer response: the closed-orbit response to every steerer supply
(the generic actuator response with the facility's steerers and orbit).

The step for a kick comes from each supply's own conversion (Translation
Service): the same kick on every steerer whatever its excitation curve.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
from dt4acc_lib.model.utils.command import ReadCommand
from dt4acc_lib.model.utils.identifiers import ConversionID, DevicePropertyID, LatticeElementPropertyID

from ..core.models import MeasurementRun, OrbitResponse
from ..facility.base import FacilitySetup
from . import response

KICK_PROPERTY = {"x": "x_kick", "y": "y_kick"}


def orbit_observables(setup: FacilitySetup) -> List[ReadCommand]:
    return [ReadCommand(id=setup.orbit_device, property=setup.orbit_properties[p]) for p in ("x", "y")]


def orbit_at_bpms(setup: FacilitySetup, bpm_index: Sequence[int]):
    kx, ky = (f"{o.id}/{o.property}" for o in orbit_observables(setup))
    idx = np.asarray(bpm_index)
    return lambda readings: np.concatenate([np.asarray(readings[kx])[idx], np.asarray(readings[ky])[idx]])


def steps_for_kick(setup: FacilitySetup, ts, kick: float) -> List[float]:
    """Supply current change for ``kick`` (rad) on each steerer."""
    out = []
    for s in setup.steerers:
        conv = ts.get(ConversionID(
            lattice_property_id=LatticeElementPropertyID(element_name=s.element, property=KICK_PROPERTY[s.plane]),
            device_property_id=DevicePropertyID(device_name=s.supply, property=setup.supply_property)))
        out.append(abs(float(conv.forward(kick) - conv.forward(0.0))))
    return out


async def measure(cs, setup: FacilitySetup, steps: Sequence[float], **kw) -> MeasurementRun:
    acts = [response.Actuator(s.supply, setup.supply_property, d) for s, d in zip(setup.steerers, steps)]
    return await response.measure(cs, acts, orbit_observables(setup), kind="steerer_response",
                                  facility=setup.name, control_system=setup.control_system, **kw)


def analyse(run: MeasurementRun, setup: FacilitySetup, bpm_index: Sequence[int],
            run_file: Optional[str] = None) -> OrbitResponse:
    ids, half, cols = response.central_differences(run, orbit_at_bpms(setup, bpm_index))
    return OrbitResponse(facility=setup.name, bpms=setup.bpms, bpm_index=list(map(int, bpm_index)),
                         steerers=ids, steerer_property=setup.supply_property, steerer_unit=setup.supply_unit,
                         steps=half, matrix=np.array(cols).T.tolist(), run=run_file)
