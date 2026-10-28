"""BESSY II storage ring, as dt4acc's BESSY II twin describes it.

Sources (dt4acc): the Liaison Manager / Translation Service tables
(``custom_facility/bessyii``, ``load_managers``), the device database
(``custom_epics/data/standard/accelerator_setup.json``) and the lattice
(``bessy2_storage_ring_reflat.json``, 6D). Magnets are driven through their
power converters; a steerer is a kick on its host sextupole (the liaison
maps supply ``HS1PD1R`` to ``S1MD1R``'s ``x_kick``). EPICS PVs
``{prefix}:{supply}:set`` / ``:rdbk``; the twin's closed orbit at every
lattice element ``{prefix}:beam:orbit:x`` / ``:y``; the tunes (phase
advance over the ring / 2 pi) ``{prefix}:TUNEZR:flq:rdH`` / ``:rdV``. Tune
correction knobs as in MML (``Tune Corrector``): Q3 (QD) and Q4 (QF).
"""
from __future__ import annotations

import functools
import json
import os
from importlib.resources import files
from pathlib import Path
from typing import Optional

from .base import FacilitySetup, Steerer

NAME = "bessyii"
EPICS_FIELDS = {"set_current": "set", "rdbk_current": "rdbk"}
MASTER_CLOCK = "MCLKHX251C"
ENERGY = 1.7185e9
TUNE_FAMILIES = ("Q3", "Q4")             # MML's "Tune Corrector" families


@functools.lru_cache(maxsize=1)
def managers():
    """(yellow pages, Liaison Manager, Translation Service) of the BESSY II twin
    (dt4acc's load_managers also returns its PV collection, not needed here)"""
    from dt4acc.custom_facility.bessyii.liasion_translator_setup import load_managers

    yp, lm, ts, *_ = load_managers()
    return yp, lm, ts


def device_database(path: Optional[str] = None) -> list:
    path = path or str(files("dt4acc").joinpath("custom_epics", "data", "standard", "accelerator_setup.json"))
    return json.loads(Path(path).read_text())


def lattice_path() -> str:
    return str(files("dt4acc").joinpath("custom_facility", "bessyii", "resources", "storage_ring", "input",
                                        "bessy2_storage_ring_reflat.json"))


def lattice(path: Optional[str] = None):
    """The twin's 6D lattice (dt4acc's BESSY II construction)."""
    import at
    from lat2db.tools.factories.pyat import factory

    seq = factory(json.loads(Path(path or lattice_path()).read_text()), energy=ENERGY)
    ring = at.Lattice(seq, name="BESSY II storage ring", energy=ENERGY)
    ring.enable_6d()
    ring.cavpts = "CAV*"
    ring.set_cavity_phase(cavpts=ring.cavpts)
    return ring


def setup(control_system: str = "epics", lattice_file: Optional[str] = None,
          device_db: Optional[str] = None) -> FacilitySetup:
    yp, lm, _ = managers()
    db = {e["name"]: e for e in device_database(device_db)}
    steerers = []
    for family, plane, prop in (("horizontal_steerers", "x", "x_kick"), ("vertical_steerers", "y", "y_kick")):
        for m in yp.get(family):
            supply = db[m]["pc"]
            (element,) = {i.element_name for i in lm.inverse_lut.get(_dev(supply)) or [] if i.property == prop}
            steerers.append(Steerer(magnet=m, supply=supply, plane=plane, element=element))
    quads = sorted({e["pc"] for e in db.values() if e.get("type") == "Quadrupole"})
    ring = lattice(lattice_file)
    bpms = [e.FamName for e in ring if type(e).__name__ == "Monitor" and e.FamName.startswith("BPMZ")]
    return FacilitySetup(
        name=NAME, control_system=control_system, lattice_file=lattice_file or lattice_path(),
        attribute_of=EPICS_FIELDS if control_system == "epics" else {},
        orbit_device="beam:orbit", orbit_properties={"x": "x", "y": "y"},
        bpms=bpms, bpm_elements=bpms, steerers=steerers, quadrupole_supplies=quads,
        quadrupole_families=["quadrupoles"],
        skew_families=["skew_quadrupoles"] if yp.get("skew_quadrupoles") else [],   # MML CQS (dt4acc with them)
        # the master clock in kHz: the twin's PV (MCLKHX251C:freq, EGU kHz) or, in-process, the
        # Liaison Manager's device (master_clock:frequency, kHz = 1e-3 Hz of the cavities)
        rf_device=MASTER_CLOCK if control_system == "epics" else "master_clock",
        rf_property="freq" if control_system == "epics" else "frequency", rf_unit="kHz",
        tune_device="TUNEZR:flq", tune_properties={"x": "rdH", "y": "rdV"},
        tune_knobs={f: _quad_supplies(lm, [m for m in yp.get("quadrupoles") if m.startswith(f)])
                    for f in TUNE_FAMILIES},
    )


def _quad_supplies(lm, magnets):
    from ..apps.loco.groups import _elements, _supplies_driving

    return _supplies_driving(lm, _elements(lm, magnets), {"B2", "main_strength"})


def _dev(supply: str):
    from dt4acc_lib.model.utils.identifiers import DevicePropertyID

    return DevicePropertyID(device_name=supply, property="set_current")
