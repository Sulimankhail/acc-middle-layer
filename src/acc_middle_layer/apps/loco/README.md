# LOCO

Linear Optics from Closed Orbits (J. Safranek, NIM A388 (1997) 27; as
MML's `loco.m`, X. Huang's notes on penalties and LM), fitting the
quadrupole errors and the BPM / steerer gains of a ring from its measured
orbit response.

## Stages

| stage | module | in | out (data model) |
|---|---|---|---|
| 1. measure | `measure.py` | control system, facility setup | `OrbitResponse` (+ `Dispersion`), `LocoMeasurement`; the `MeasurementRun`s behind them |
| 2. model | `model.py` | facility lattice, Liaison Manager, Translation Service | `OrmModel` (linear response), `SupplyModel` (parameter groups) |
| 3. fit | `fit.py`, `by_supply.py` | `OrbitResponse`, model | `LocoResult` |

Stage 1 is built from the smaller apps `apps/steerer_response` and
`apps/rf_response` (each the generic `apps/response` actuator response);
stages 2 and 3 run offline, without a control system, from the saved models.

## Model

* **Response**: `OrmModel` computes the linear 6D closed-orbit response at
  fixed RF of thin steerers at the BPMs from one `find_m66`: for a kick e
  right after steerer j (at a = j + 1), z_a = (1 − M_a)⁻¹ e with M_a the
  one-turn matrix at a, then T(a → i) z_a at BPM i (path-length / dispersion
  term included through the 6D matrices).
* **Parameter groups by supply** (`SupplyModel`, MML's QuadFit 1): the
  facility's lattice as an in-process twin (`control.sim`), supplies settled
  at their nominal currents, group currents applied through the Liaison
  Manager and Translation Service -- every slice and component a supply
  drives, with the facility's excitation curves. This is what the dt4acc
  twin does, so the model reproduces a twin measurement to the
  linearisation floor (MAX IV R1: 8e-6).
* **Units**: steerer columns per A of the steerer supply; the kick per A
  from each supply's own conversion over the measurement's ±step.

## Fit

`M_fit = G · M_model(p) · C`, G / C diagonal BPM / steerer gains;
Levenberg–Marquardt on χ² = Σ((M_meas − M_fit)/σ)², σ per column =
σ_BPM / (√2 · step); SVD of the column-normalised normal matrix, singular
values below 1e-9 of the largest cut (the BPM × steerer gain product is
degenerate). The same χ² decides the step and its acceptance -- MML's
`loco.m` solves the step with the weighted dispersion but accepts it by an
unweighted χ², which stalls by-supply fits (see dt4acc_agent
`scripts/mml_oracle/LOCO.md`).

## Results so far (MAX IV R1, by supply, 7 supplies, errors 1.5e-3 rms)

| where | model check at truth | fitted − injected |
|---|---|---|
| in-process sim, 4 + 4 steerers | 8.2e-6 | 3.7e-7 rms |
| dt4acc twin over Tango, 2 + 2 steerers | 8.2e-6 | 3.8e-7 rms |

## Run

`examples/maxiv_r1/loco_closed_loop.py --control sim|tango`.

## To do

dispersion column in the fit (weighted, one χ²), per-magnet groups, skew /
coupling, constraints for degenerate groups, error bars σ²(JᵀJ)⁻¹,
BESSY II (EPICS).
