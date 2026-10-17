"""Data models of everything this package produces (pydantic): measurement
events and runs, orbit response matrices, LOCO parameter groups and results.

Every model carries names and units with the numbers, and saves / loads as
JSON (``save`` / ``load``); arrays are lists in the model, ``numpy`` views
via the ``*_array`` helpers.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, TypeVar, Union

import numpy as np
from pydantic import BaseModel, Field

M = TypeVar("M", bound="Model")
Number = Union[float, int]
Reading = Union[Number, List[Number], str, None]


class Model(BaseModel):
    model_config = {"extra": "forbid"}

    def save(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.write_text(self.model_dump_json(indent=1))
        return path

    @classmethod
    def load(cls: Type[M], path: Union[str, Path]) -> M:
        return cls.model_validate(json.loads(Path(path).read_text()))


# --- commands and measurement documents ---------------------------------------

class CommandRecord(Model):
    """update(id, property, value) as given or as executed."""

    id: str
    property: str
    value: Number
    behaviour_on_error: str = "stop"

    @classmethod
    def from_command(cls, cmd) -> "CommandRecord":
        boe = getattr(cmd.behaviour_on_error, "name", str(cmd.behaviour_on_error))
        return cls(id=cmd.id, property=cmd.property, value=float(cmd.value), behaviour_on_error=boe)


class Event(Model):
    """One measurement step: the commands as given (maybe delta_) and as
    executed (absolute), and what the detectors read after settling."""

    step: int
    given: List[CommandRecord]
    executed: List[CommandRecord]
    ok: bool = True
    error: Optional[str] = None
    readings: Dict[str, Reading] = Field(default_factory=dict)
    t_start: float
    t_end: float


class MeasurementRun(Model):
    """The documents of one Measurement Execution Engine run."""

    kind: str                                   # e.g. "orbit_response"
    facility: str
    control_system: str                         # "tango", "epics", "sim"
    started: float = Field(default_factory=time.time)
    reference: Dict[str, Reading] = Field(default_factory=dict)   # delta_ references
    metadata: Dict[str, Any] = Field(default_factory=dict)
    events: List[Event] = Field(default_factory=list)
    stopped_at: Optional[int] = None


# --- orbit response ------------------------------------------------------------

class OrbitResponse(Model):
    """Closed-orbit response to steerers, rows = BPMs (x then y).

    ``matrix[i][j]``: orbit change at row i per unit of steerer j's
    ``steerer_property`` (``steerer_unit``), central difference over
    +-``steps[j]``."""

    facility: str
    bpms: List[str]
    bpm_index: List[int]                        # into the orbit arrays (lattice element index)
    planes: List[str] = ["x", "y"]
    orbit_unit: str = "m"
    steerers: List[str]
    steerer_property: str
    steerer_unit: str
    steps: List[float]
    matrix: List[List[float]]
    run: Optional[str] = None                   # MeasurementRun file it was derived from
    notes: Dict[str, Any] = Field(default_factory=dict)

    def matrix_array(self) -> np.ndarray:
        return np.asarray(self.matrix, float)


class Dispersion(Model):
    """Closed-orbit change per unit of the RF, rows = BPMs (x then y)."""

    facility: str
    bpms: List[str]
    bpm_index: List[int]
    orbit_unit: str = "m"
    rf_device: str
    rf_property: str
    rf_unit: str
    step: float
    eta: List[float]
    run: Optional[str] = None

    def eta_array(self) -> np.ndarray:
        return np.asarray(self.eta, float)


# --- LOCO ------------------------------------------------------------------------

class ParameterGroup(Model):
    """A fit parameter: one device (e.g. a power supply), varied relative to
    ``nominal``; what it drives in the lattice is the Liaison Manager's."""

    device: str
    property: str
    nominal: float
    unit: str


class LocoMeasurement(Model):
    """LOCO stage 1: what was measured, by reference to the smaller apps'
    artefacts (each saved as its own model)."""

    facility: str
    orbit_response: str                         # OrbitResponse file
    dispersion: Optional[str] = None            # Dispersion file
    kick_rad: float
    notes: Dict[str, Any] = Field(default_factory=dict)


class LocoResult(Model):
    facility: str
    response: Optional[str] = None              # OrbitResponse file
    groups: List[ParameterGroup]
    fitted_relative: List[float]                # (value / nominal - 1) per group
    truth_relative: Optional[List[float]] = None    # closed-loop tests: what was injected
    bpm_gain: List[float]
    steerer_gain: List[float]
    chi2: List[float]                           # per iteration, chi2 / N
    lam: List[float]
    n_singular_values: List[int]
    sigma: Dict[str, Any] = Field(default_factory=dict)       # noise model used
    model_check: Dict[str, float] = Field(default_factory=dict)
    settings: Dict[str, Any] = Field(default_factory=dict)

    def fit_minus_truth(self) -> Optional[np.ndarray]:
        if self.truth_relative is None:
            return None
        return np.asarray(self.fitted_relative) - np.asarray(self.truth_relative)
