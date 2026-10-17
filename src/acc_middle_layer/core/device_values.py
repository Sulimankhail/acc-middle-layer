"""A device's value from the lattice, through the Liaison Manager and the
Translation Service.

A device drives several lattice properties (a combined-function supply:
every slice's dipole, quadrupole and sextupole share). Each, translated
forward with that device's own conversion, gives a value for the device;
written through the liaison they all agree. A lattice file need not lie in
that image, so the device value is their median (outliers drop out; no rule
on property names). Same rule as dt4acc's twin (custom_tango/ioc/device_values).
"""
from __future__ import annotations

from statistics import median
from typing import Callable, Optional, Sequence

from dt4acc_lib.model.utils.identifiers import ConversionID, DevicePropertyID, LatticeElementPropertyID


def lattice_ids(lm, device_id: str, prop: str) -> Sequence[LatticeElementPropertyID]:
    return lm.inverse_lut.get(DevicePropertyID(device_name=device_id, property=prop)) or []


def device_value(lm, ts, read: Callable[[str, str], float], device_id: str, prop: str) -> Optional[float]:
    dev = DevicePropertyID(device_name=device_id, property=prop)
    out = []
    for lat in lattice_ids(lm, device_id, prop):
        try:
            conv = ts.get(ConversionID(lattice_property_id=lat, device_property_id=dev))
            out.append(float(conv.forward(float(read(lat.element_name, lat.property)))))
        except Exception:  # noqa: BLE001 -- a property that does not translate is left out
            continue
    return median(out) if out else None


def devices_with(lm, prop: str = "set_current") -> Sequence[str]:
    return [e.dev_id.device_name for e in lm.inverse_lut.lut if e.dev_id.property == prop]
