"""What an application needs to know about a facility, as a data model."""
from __future__ import annotations

from typing import Dict, List, Optional

from ..core.models import Model


class Steerer(Model):
    magnet: str
    supply: str
    plane: str                  # "x" or "y"
    element: str                # lattice element the kick is on


class FacilitySetup(Model):
    """Names and addresses for applications on one facility and control
    system. Commands use the Liaison Manager's device view (device,
    liaison property); ``attribute_of`` maps a liaison property to the
    control system's attribute / PV field."""

    name: str
    control_system: str
    lattice_file: Optional[str] = None
    attribute_of: Dict[str, str] = {}
    orbit_device: str                       # where the closed orbit is read
    orbit_properties: Dict[str, str]        # plane -> property ("x" -> "orbit_x")
    bpms: List[str]
    bpm_elements: List[str]                 # lattice element of each BPM
    steerers: List[Steerer]
    quadrupole_supplies: List[str]
    quadrupole_families: List[str] = []     # yellow-pages families (fit by magnet)
    skew_families: List[str] = []           # yellow-pages families of skew quadrupoles
    rf_device: Optional[str] = None
    rf_property: Optional[str] = None
    rf_unit: Optional[str] = None
    supply_property: str = "set_current"
    supply_unit: str = "A"
    tune_device: Optional[str] = None       # where the tunes are read
    tune_properties: Dict[str, str] = {}    # plane -> property ("x" -> "hor")
    tune_knobs: Dict[str, List[str]] = {}   # knob -> the supplies it moves together


def bpm_index(setup: FacilitySetup, ring) -> List[int]:
    """Index of each BPM's lattice element (the twin's orbit arrays are per element)."""
    names = {e.FamName: k for k, e in enumerate(ring)}
    return [names[b] for b in setup.bpm_elements]
