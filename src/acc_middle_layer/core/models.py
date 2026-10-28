"""Data models of everything this package produces (pydantic): measurement
events and runs, orbit response matrices, LOCO parameter groups and results.

Every model carries names and units with the numbers, and saves / loads as
JSON (``save`` / ``load``); arrays are lists in the model, ``numpy`` views
via the ``*_array`` helpers.
"""
from __future__ import annotations

import gzip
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
        """JSON; gzip compressed if the name ends in .gz"""
        path = Path(path)
        if path.suffix == ".gz":
            with gzip.open(path, "wt") as fp:
                fp.write(self.model_dump_json())
        else:
            path.write_text(self.model_dump_json(indent=1))
        return path

    @classmethod
    def load(cls: Type[M], path: Union[str, Path]) -> M:
        path = Path(path)
        if path.suffix == ".gz":
            with gzip.open(path, "rt") as fp:
                return cls.model_validate(json.loads(fp.read()))
        return cls.model_validate(json.loads(path.read_text()))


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


class BpmNoise(Model):
    """BPM noise: the orbit read ``n_reads`` times, ``interval`` s apart, with
    nothing changed; per BPM and plane the mean and the standard deviation
    (ddof 1) of one reading. Rows of ``readings``: one read, BPMs x then y."""

    facility: str
    control_system: str
    bpms: List[str]
    bpm_index: List[int]
    orbit_unit: str = "m"
    n_reads: int
    interval: float                             # s
    mean_x: List[float]
    mean_y: List[float]
    std_x: List[float]
    std_y: List[float]
    readings: List[List[float]] = Field(default_factory=list)
    t: float = Field(default_factory=time.time)

    def sigma_rows(self) -> np.ndarray:
        """one reading's sigma per response row (BPMs x then y)"""
        return np.concatenate([np.asarray(self.std_x, float), np.asarray(self.std_y, float)])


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

class GroupChange(Model):
    device: str
    property: str
    before: float
    after: float
    fitted: float                               # the LocoResult's p for this group


class LocoState(Model):
    label: str                                  # nominal | errors | corrected_1 | ...
    measurement: str                            # LocoMeasurement file
    result: str                                 # LocoResult file
    correction: Optional[str] = None            # Correction applied *after* this state


class LocoCampaign(Model):
    """A sequence of LOCO measurements and fits on one machine, in order."""

    facility: str
    control_system: str
    groups: str
    states: List[LocoState] = Field(default_factory=list)
    notes: Dict[str, Any] = Field(default_factory=dict)


class Correction(Model):
    """What a LOCO correction wrote: every group from ``before`` to
    ``after`` (relative groups: before / (1 + fraction p); absolute:
    before - fraction p scale)."""

    facility: str
    result: Optional[str] = None                # LocoResult file it applied
    fraction: float = 1.0
    changes: List[GroupChange]
    t: float = Field(default_factory=time.time)

class ParameterGroup(Model):
    """A fit parameter: one device property of the Liaison Manager (a power
    supply's current, a magnet's main strength, ...); what it drives in the
    lattice is the Liaison Manager's. ``relative``: value = nominal (1 + p);
    ``absolute`` (nominal ~ 0, e.g. skew quadrupoles): value = nominal + p * scale."""

    device: str
    property: str
    nominal: float
    unit: str
    kind: str = "supply"                        # supply | magnet | skew
    mode: str = "relative"                      # relative | absolute
    scale: float = 1.0

    def value(self, p: float) -> float:
        return self.nominal * (1 + p) if self.mode == "relative" else self.nominal + p * self.scale

    @property
    def key(self) -> str:
        """how fit stages and bounds refer to the group"""
        return f"{self.device}:{self.property}"


class OpticsAtBpms(Model):
    """Linear optics of a lattice model at the BPMs."""

    bpms: List[str]
    s: List[float]                              # m
    beta_x: List[float]                         # m
    beta_y: List[float]                         # m
    eta_x: List[float]                          # m

    def array(self, name: str) -> np.ndarray:
        return np.asarray(getattr(self, name), float)


class LocoMeasurement(Model):
    """LOCO stage 1: what was measured, by reference to the smaller apps'
    artefacts (each saved as its own model)."""

    facility: str
    orbit_response: str                         # OrbitResponse file
    dispersion: Optional[str] = None            # Dispersion file
    bpm_noise: Optional[str] = None             # BpmNoise file
    kick_rad: float
    notes: Dict[str, Any] = Field(default_factory=dict)


class FitOptions(Model):
    """Options of one Levenberg-Marquardt fit (LOCO stage 3).

    Stops after ``max_iter`` iterations, when no step lowers chi2, when an
    accepted step lowers chi2 by less than ``ftol`` (relative), or when every
    component of an accepted step is within ``atol + rtol * |x|`` (0: off).
    ``bounds`` limit the group parameters p (each group's own convention:
    relative or absolute, see ParameterGroup), for all groups or per group
    key ``device:property`` (``group_bounds``, taking precedence); a step
    is projected onto them."""

    max_iter: int = 6
    lam0: float = 1e-3                          # starting Levenberg-Marquardt lambda
    lam_up: float = 10.0                        # lambda factor after a rejected step
    lam_down: float = 10.0                      # lambda divisor after an accepted step
    lam_max: float = 1e12                       # give up the iteration beyond
    ftol: float = 0.0
    rtol: float = 0.0
    atol: float = 0.0
    sv_cut: float = 1e-9                        # singular values below sv_cut * largest are cut
    jacobian_step: float = 1e-4                 # central difference step on p
    # recompute: the parameter derivatives by central differences at every iteration;
    # fixed: computed once (or loaded, LocoJacobian) and reused for every iteration and stage
    jacobian: str = "recompute"
    bounds: Optional[List[float]] = None        # [lower, upper] for every group parameter
    group_bounds: Dict[str, List[float]] = Field(default_factory=dict)


class FitStage(Model):
    """One fit of a LOCO plan: which parameters it fits, with which options.

    Groups by key ``device:property`` (``groups``) or by kind (``kinds``:
    supply, magnet, skew); neither: all groups. Groups not fitted keep their
    current values, as do the gains that are switched off."""

    name: str
    groups: Optional[List[str]] = None
    kinds: Optional[List[str]] = None
    bpm_gain: bool = True
    steerer_gain: bool = True
    options: FitOptions = Field(default_factory=FitOptions)


class LocoFitPlan(Model):
    """The fits of LOCO stage 3, one after the other: each stage starts from
    the parameters and gains the previous one ended with."""

    stages: List[FitStage]


class FitStageResult(Model):
    name: str
    groups: List[str]                           # keys of the groups fitted
    bpm_gain: bool
    steerer_gain: bool
    options: FitOptions
    chi2: List[float]                           # start, then per iteration (chi2 / N)
    lam: List[float]
    n_singular_values: List[int]
    termination: str                            # max_iter | ftol | xtol | no_step_accepted
    at_bound: List[str] = Field(default_factory=list)   # keys of groups that ended on a bound
    jacobian: str = "recomputed per iteration"  # or where the fixed derivatives came from
    seconds: float = 0.0


class LocoJacobian(Model):
    """The model response and its derivatives by the group parameters, at p
    (``at``): ``model_response`` = M(p), ``derivatives[k]`` = dM/dp_k by
    central differences over +-``step``; rows = BPMs (x then y), columns =
    the steerers of the OrbitResponse it was computed for. May hold more
    groups than a fit stage uses: a stage takes its columns by group key."""

    facility: str
    response: Optional[str] = None              # OrbitResponse file
    bpms: List[str]
    steerers: List[str]
    steps: List[float]                          # the response's steerer steps
    groups: List[ParameterGroup]
    at: List[float]
    step: float
    model_response: List[List[float]]
    derivatives: List[List[List[float]]]        # [group][row][column]
    seconds: float = 0.0
    t: float = Field(default_factory=time.time)

    def keys(self) -> List[str]:
        return [g.key for g in self.groups]

    def derivative_arrays(self, keys: List[str]) -> np.ndarray:
        """dM/dp for the groups ``keys``, in that order: (n_keys, rows, columns)"""
        own = {k: i for i, k in enumerate(self.keys())}
        missing = [k for k in keys if k not in own]
        if missing:
            raise ValueError(f"the Jacobian has no derivatives for {missing[:5]}")
        d = np.asarray(self.derivatives, float)
        return d[[own[k] for k in keys]] if keys else d[:0]

    def check_compatible(self, response: "OrbitResponse", groups: List[ParameterGroup], rtol: float = 1e-9):
        """raise unless the Jacobian belongs to this measurement and these groups (same
        BPMs, steerers, steps; every group present with the same nominal value)"""
        problems = []
        if self.bpms != response.bpms:
            problems.append("BPMs differ")
        if self.steerers != response.steerers:
            problems.append("steerers differ")
        elif not np.allclose(self.steps, response.steps, rtol=rtol, atol=0):
            problems.append("steerer steps differ")
        own = {g.key: g for g in self.groups}
        for g in groups:
            j = own.get(g.key)
            if j is None:
                problems.append(f"no group {g.key}")
            elif not np.isclose(j.nominal, g.nominal, rtol=rtol, atol=1e-12) or j.mode != g.mode or j.scale != g.scale:
                problems.append(f"group {g.key}: nominal {j.nominal} / {j.mode} vs {g.nominal} / {g.mode}")
        if problems:
            raise ValueError("Jacobian does not match: " + "; ".join(problems[:8]))


class LocoResult(Model):
    facility: str
    response: Optional[str] = None              # OrbitResponse file
    groups: List[ParameterGroup]
    fitted_relative: List[float]                # per group: p (relative: value / nominal - 1; absolute: in scale)
    truth_relative: Optional[List[float]] = None    # closed-loop tests: what was injected, same convention
    bpm_gain: List[float]
    steerer_gain: List[float]
    chi2: List[float]                           # per iteration, chi2 / N
    lam: List[float]
    n_singular_values: List[int]
    sigma: Dict[str, Any] = Field(default_factory=dict)       # noise model used
    model_check: Dict[str, float] = Field(default_factory=dict)
    design_optics: Optional[OpticsAtBpms] = None    # model with all groups at nominal
    fitted_optics: Optional[OpticsAtBpms] = None    # model with the fitted groups
    truth_optics: Optional[OpticsAtBpms] = None     # closed-loop tests: model with the injected errors
    stages: List[FitStageResult] = Field(default_factory=list)  # the plan's fits; chi2 / lam above: all of them
    settings: Dict[str, Any] = Field(default_factory=dict)

    def fit_minus_truth(self) -> Optional[np.ndarray]:
        if self.truth_relative is None:
            return None
        return np.asarray(self.fitted_relative) - np.asarray(self.truth_relative)


class DispersionComparison(Model):
    """Dispersion at the BPMs, orbit change per Hz of RF: measured, and of the
    model at design and with the fit (through the fitted BPM gains)."""

    bpms: List[str]
    measured: List[float]                       # rows: BPMs x then y
    design: List[float]
    fitted: List[float]


class Correlation(Model):
    a: str
    b: str
    rho: float


class LocoDiagnostics(Model):
    """What a LOCO fit looks like, for the user to judge it (LOCO review,
    data inspection): residuals per BPM and steerer (in sigma of the fit's
    weights and in m), devices that stand out, parameter errors and the
    correlation of the fit parameters from (J^T J)^-1 at the fitted point,
    the sensitivity of each BPM to each group, the dispersion.

    ``parameter_error``: from the weights as given; ``error_scale`` =
    sqrt(chi2 / (N - n_free)) -- above 1 the weights underestimate the noise
    (or the model misses something), ``parameter_error_scaled`` includes it."""

    facility: str
    result: Optional[str] = None                # LocoResult file
    response: Optional[str] = None              # OrbitResponse file
    bpms: List[str]
    steerers: List[str]
    groups: List[str]                           # group keys
    n_data: int
    n_free: int                                 # parameters + gains, minus the singular values cut
    chi2_per_n: float
    error_scale: float
    fitted_response: List[List[float]]          # G M(p) C, rows: BPMs x then y
    residual_rms_bpm: List[float]               # per row, over steerers, in sigma
    residual_rms_bpm_m: List[float]             # per row, m per steerer unit
    residual_rms_steerer: List[float]           # per steerer, over rows, in sigma
    outlier_bpms: List[str]                     # name:plane, residual rms > outlier_factor x median
    outlier_steerers: List[str]
    outlier_factor: float
    parameter_error: List[float]                # per group, as p
    parameter_error_scaled: List[float]
    bpm_gain_error: List[float] = Field(default_factory=list)
    steerer_gain_error: List[float] = Field(default_factory=list)
    correlation: List[List[float]]              # groups x groups
    strongest_correlations: List[Correlation]
    sensitivity: List[List[float]]              # [row][group]: rms over steerers of dM/dp, m per steerer unit
    jacobian: str = ""                          # where the parameter derivatives came from
    dispersion: Optional[DispersionComparison] = None
    t: float = Field(default_factory=time.time)


# --- qualifying the control system interface ------------------------------------------

class ActuatorCheck(Model):
    """One actuator qualified (apps.qualify): setpoint + step written, read back,
    the observables' response timed, the old setpoint written back. Times in s
    from the write; ``change_times``: every change of the observables seen."""

    device: str
    property: str
    step: float
    unit: str = ""
    status: str                                 # ok | no_readback | write_failed | setpoint_mismatch |
                                                # no_response | not_settled | not_restored
    detail: str = ""
    setpoint_before: Optional[float] = None
    setpoint_read: Optional[float] = None
    response_time: Optional[float] = None       # first change of the observables
    settled_time: Optional[float] = None        # last change before they stayed for `stable`
    change_times: List[float] = Field(default_factory=list)
    response_max: Dict[str, float] = Field(default_factory=dict)    # per observable, max |change|
    restore_time: Optional[float] = None
    restore_error: Dict[str, float] = Field(default_factory=dict)   # per observable, max |back - before|
    restored: bool = False


class Qualification(Model):
    """The control system interface qualified for a measurement (LOCO step 0):
    per actuator an ActuatorCheck; suggested settle parameters for the
    Measurement Execution Engine: ``suggested_stable`` (margin x the longest gap
    between two updates of the observables while settling), ``suggested_timeout``
    (margin x the slowest settling)."""

    facility: str
    control_system: str
    observables: List[str]
    stable: float                               # used here: unchanged for this long = settled
    timeout: float
    poll: float
    checks: List[ActuatorCheck]
    counts: Dict[str, int] = Field(default_factory=dict)
    passed: bool = False
    max_update_gap: Optional[float] = None
    suggested_stable: Optional[float] = None
    suggested_timeout: Optional[float] = None
    seconds: float = 0.0
    t: float = Field(default_factory=time.time)


# --- tune correction ----------------------------------------------------------------

class TuneKnob(Model):
    """Supplies moved together by one relative step: each supply's current
    I0 (1 + k), I0 its current when the response was measured."""

    name: str                                   # e.g. a yellow-pages family ("Q3")
    supplies: List[str]
    property: str = "set_current"
    unit: str = "A"
    nominal: List[float]                        # I0 per supply


class TuneResponse(Model):
    """Tune change per unit relative knob step, rows = planes (x, y),
    central difference over +-``step``."""

    facility: str
    knobs: List[TuneKnob]
    planes: List[str] = ["x", "y"]
    tune_unit: str = "1"                        # phase advance / 2 pi
    step: float                                 # relative knob step
    tunes: List[float]                          # at the reference (all knobs at nominal)
    matrix: List[List[float]]                   # [plane][knob]
    run: Optional[str] = None                   # MeasurementRun file

    def matrix_array(self) -> np.ndarray:
        return np.asarray(self.matrix, float)


class TuneIteration(Model):
    tunes_before: List[float]
    knob_steps: List[float]                     # relative k per knob, as applied
    changes: List[GroupChange]                  # every supply, before / after (fitted = its knob's k)
    tunes_after: List[float]


class TuneCorrection(Model):
    """Tunes to ``target`` with the knobs of a TuneResponse: per iteration
    k = pinv(M) (target - tunes) (SVD, singular values below ``rcond`` of the
    largest cut), applied as I += k I0."""

    facility: str
    response: Optional[str] = None              # TuneResponse file
    target: List[float]
    condition_number: float
    rcond: float
    tolerance: float
    iterations: List[TuneIteration] = Field(default_factory=list)
    converged: bool = False
    t: float = Field(default_factory=time.time)
