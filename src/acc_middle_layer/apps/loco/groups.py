"""LOCO stage 2: which parameter groups to fit (MML's QuadFit / SkewFit
options), all from the Liaison Manager and the yellow pages:

* ``by_supply``: every power supply driving a family's magnets (MML QuadFit 1);
* ``by_magnet``: every magnet's own device, (magnet, main_strength) (QuadFit 5);
* ``skew``: the supplies of the skew-quadrupole families, absolute steps
  (nominal ~ 0) (SkewFit).

Nominal values are read from the control system (a twin, the machine or the
model) by the caller: ``groups(...)`` returns (device, property, kind, mode,
scale) and ``with_nominal`` fills in the values.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Set

from dt4acc_lib.model.utils.identifiers import DevicePropertyID

from ...core.models import ParameterGroup
from ...facility.base import FacilitySetup

SUPPLY, MAGNET, SKEW = "supply", "magnet", "skew"


def _elements(lm, magnets: Sequence[str]) -> Set[str]:
    out = set()
    for m in magnets:
        out |= {i.element_name for i in lm.inverse_lut.get(DevicePropertyID(device_name=m, property="main_strength")) or []}
    return out


def _supplies_driving(lm, elements: Set[str], props: Set[str]) -> List[str]:
    return sorted(e.dev_id.device_name for e in lm.inverse_lut.lut
                  if e.dev_id.property == "set_current"
                  and any(i.element_name in elements and i.property in props for i in e.lat_ids))


def by_supply(setup: FacilitySetup, yp, lm, families: Sequence[str] = ()) -> List[Dict]:
    fams = families or setup.quadrupole_families
    elems = _elements(lm, [m for f in fams for m in yp.get(f)])
    return [dict(device=d, property="set_current", unit="A", kind=SUPPLY)
            for d in _supplies_driving(lm, elems, {"B2", "main_strength"})]


def by_magnet(setup: FacilitySetup, yp, lm, families: Sequence[str] = ()) -> List[Dict]:
    fams = families or setup.quadrupole_families
    return [dict(device=m, property="main_strength", unit="1/m^2", kind=MAGNET)
            for f in fams for m in yp.get(f)]


def skew(setup: FacilitySetup, yp, lm, families: Sequence[str] = (), scale: float = 1.0) -> List[Dict]:
    fams = families or setup.skew_families
    elems = _elements(lm, [m for f in fams for m in yp.get(f)])
    return [dict(device=d, property="set_current", unit="A", kind=SKEW, mode="absolute", scale=scale)
            for d in _supplies_driving(lm, elems, {"A2"})]


def with_nominal(specs: Sequence[Dict], read: Callable[[str, str], float]) -> List[ParameterGroup]:
    return [ParameterGroup(nominal=float(read(s["device"], s["property"])), **s) for s in specs]
