# LOCO

Linear Optics from Closed Orbits (J. Safranek, NIM A388 (1997) 27; as
MML's `loco.m`, X. Huang's notes on penalties and LM), fitting the
quadrupole errors and the BPM / steerer gains of a ring from its measured
orbit response.

## Stages

| stage | module | in | out (data model) |
|---|---|---|---|
| 1. measure | `measure.py` | control system, facility setup | (`BpmNoise`), `OrbitResponse` (+ `Dispersion`), `LocoMeasurement`; the `MeasurementRun`s behind them |
| 2. model | `model.py` | facility lattice, Liaison Manager, Translation Service | `OrmModel` (linear response), `SupplyModel` (parameter groups) |
| 2b. groups | `groups.py` | Liaison Manager, yellow pages | parameter groups: by supply (QuadFit 1), by magnet (QuadFit 5), skew supplies (SkewFit, absolute) |
| 3. fit | `fit.py`, `run.py` | `OrbitResponse`, groups, model | `LocoResult` (with design / fitted / injected optics at the BPMs) |
| 4. correct | `correct.py` | `LocoResult`, control system | `Correction` (every group before / after) |
| 3b. inspect | `diagnostics.py` | `LocoResult`, `OrbitResponse` (+ `Dispersion`, `LocoJacobian`) | `LocoDiagnostics`: residuals per BPM / steerer, outliers, parameter errors, correlation, sensitivity, dispersion |
| plots | `plots.py` | `LocoCampaign`, `LocoResult`, `LocoDiagnostics` | β-beat per state, fitted vs injected, χ²; response maps and 3D, Jacobian sensitivity, correlation, residuals, parameters ± errors, dispersion |

Fitting never changes the machine; applying a fit is the separate stage 4.
`examples/loco_correction.py` runs nominal → errors → corrected and writes a
`LocoCampaign`; `examples/plot_loco_campaign.py` plots it.

Stage 1 is built from the smaller apps `apps/steerer_response` and
`apps/rf_response` (each the generic `apps/response` actuator response);
stages 2 and 3 run offline, without a control system, from the saved models.

## Model

* **Response**: `OrmModel` computes the linear 6D closed-orbit response at
  fixed RF of thin steerers at the BPMs from one `find_m66`: for a kick e
  right after steerer j (at a = j + 1), z_a = (1 − M_a)⁻¹ e with M_a the
  one-turn matrix at a, then T(a → i) z_a at BPM i (path-length / dispersion
  term included through the 6D matrices).
* **Parameter groups** (`GroupModel`; any (device, property) of the
  Liaison Manager): the facility's lattice as an in-process twin
  (`control.sim`), supplies settled at their nominal currents, groups
  applied through the Liaison Manager and Translation Service -- every slice
  and component a supply drives, with the facility's excitation curves. This is what the dt4acc
  twin does, so the model reproduces a twin measurement to the
  linearisation floor (MAX IV R1: 8e-6).
* **Steerers**: a thin `Corrector` (MAX IV) or a kick on a host magnet
  (BESSY II: the liaison maps supply `HS1PD1R` to sextupole `S1MD1R`'s
  `x_kick`, written as its dipole term). The kick vector at the element's
  exit is (θ L/2, θ): a dipole field spread over length L also offsets the
  orbit (BESSY II model at truth: 3.7e-2 without it, 5e-5 with it).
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

### Fit options and stages

The fit is under the user's control at each step (LOCO review, 9 December
2025, `docs/loco_review_minutes_01.pdf`):

* `FitOptions`: `max_iter`; Levenberg–Marquardt `lam0`, `lam_up`,
  `lam_down`, `lam_max`; stop when an accepted step lowers χ² by less than
  `ftol` (relative) or when every step component is within
  `atol + rtol·|x|`; `sv_cut`; `jacobian_step`; `bounds` on the group
  parameters (all groups, or per group in `group_bounds` by key
  `device:property`), applied by projecting each trial step.
* `FitStage`: which groups (`groups` by key, or `kinds`: supply, magnet,
  skew; `groups: []` fits gains only), BPM gains and steerer gains switched
  separately, its `FitOptions`. Groups and gains not fitted keep their
  current values.
* `LocoFitPlan`: stages one after the other, each starting from the
  parameters and gains the one before ended with; JSON, e.g.
  `examples/fit_plans/gains_then_quadrupoles.json` (gains; quadrupoles with
  gains fixed, ±2 %; everything); `--fit-plan` in the examples.

### Weights: BPM noise per BPM

σ of a response element = σ of one reading of its BPM / (√2 · step of the
steerer). One σ for every BPM (`bpm_sigma`), or measured per BPM and plane:
`apps/bpm_noise` reads the orbit N times with nothing changed (`BpmNoise`:
mean, σ, the readings), LOCO stage 1 does it first if asked
(`noise_reads`), and the fit weighs each BPM's rows with its σ, floored at
`noise_floor` (0.1) times the plane's median so that a stuck BPM cannot take
over. `LocoResult.sigma` lists BPMs with no noise at all (stuck?) and
those above 5 times the median. A twin's orbit has no noise: the fit then
falls back to one σ and says so; the in-process sim can add noise per BPM
(`orbit_noise`) for studies. `--noise-reads`, `--uniform-weights`,
`--sim-bpm-noise`, `--sim-noisy-bpms` in `examples/loco_closed_loop.py`.

### Inspecting a fit

`diagnostics.from_result` (or `--diagnostics` in `examples/loco_closed_loop.py`,
or `examples/loco_diagnostics.py` for a saved result) writes a
`LocoDiagnostics` and its plots (`plots.diagnostics`):

* residuals per BPM (each plane) and per steerer, in σ of the fit's weights
  and in m; those above `outlier_factor` (3) times the median are listed --
  a BPM reading nonsense, a steerer with a wrong calibration;
* parameter errors from (JᵀJ)⁻¹ at the fitted point (the same weights and
  gains as the fit; the degenerate BPM × steerer gain product cut), with the
  scale √(χ²/(N − n_free)): about 1 when the weights describe the noise,
  above when the model misses something (an insertion device, a wavelength
  shifter) or the weights are too small; the correlation of the fit
  parameters and its strongest pairs;
* the sensitivity of each BPM to each group (rms over the steerers of
  dM/dp), the measured and the fitted response (maps and 3D), the dispersion
  measured vs the model at design and with the fit.

### Jacobian: compute once, save, reuse

The parameter part of the Jacobian (dM/dp, central differences: two model
responses per group) is most of the fit time. `LocoJacobian` holds the model
response M(p) and dM/dp for every group at p (`compute_jacobian`), with the
BPMs, steerers, steps and groups (nominal values) it was computed for; saved
as JSON or `.json.gz`. A stage with `FitOptions.jacobian = "fixed"` reuses
it for every iteration (χ² is still evaluated with the full model); it may
hold more groups than the stage fits, the stage takes its columns by key.
Loading checks it against the measurement and the groups (BPMs, steerers,
steps, nominal values) and refuses a mismatch. `--jacobian-out` /
`--jacobian-in` in the examples; `examples/fit_plans/fixed_jacobian.json`.
Default (`"recompute"`): finite differences at every iteration, as before.

`LocoResult.stages` records per stage the groups fitted, the switches, the
options, χ² / λ / singular values per iteration, why it stopped (`max_iter`,
`ftol`, `xtol`, `no_step_accepted`), the groups that ended on a bound and
where its Jacobian came from;
`chi2` / `lam` of the result run over all stages. Without a plan: one stage,
all groups, both gains, `--iter` iterations (as before).

## Results so far (by supply, closed loop)

| facility | where | steerers | groups | model check at truth | fitted − injected (rms) |
|---|---|---|---|---|---|
| MAX IV R1 | in-process sim | 4 + 4 | 7 | 8.2e-6 | 3.7e-7 (injected 1.5e-3) |
| MAX IV R1 | dt4acc twin, Tango (prototype) | 36 + 36 | 7 | 8.4e-6 | 2.9e-7 (injected 1.5e-3) |
| BESSY II | in-process sim | 48 + 64 | 54 | 7.1e-5 | 6.3e-5 (injected 1.7e-3) |
| BESSY II | dt4acc twin, EPICS (z3) | 48 + 64 | 54 | 7.1e-5 (= sim, to all digits) | 6.3e-5 (= sim) |

Correction loop, BESSY II, by supply (`results/bessyii/correction_sim` and
`correction_epics`, plots in `plots/`): β-beat from the injected supply
errors 6.58 % (x) / 2.63 % (y) rms; after one correction the remaining error
is the fit's (6e-5), β-beat 0.004 % / 0.003 %. The EPICS twin on z3 gives
the same numbers as the sim.

Correction loop, MAX IV R1, by supply, 36 + 36 steerers, 7 groups
(`results/maxiv_r1/correction_tango`, dt4acc twin over Tango on z3, 59 min):
β-beat from the injected supply errors (1.47e-3 rms) 1.34 % (x) rms; after
one correction 0.000 %, fitted − injected 2.9e-7 -- the same numbers as the
in-process sim.

The BESSY II floor (5e-5) is the focusing inside the host sextupoles, which
the thin-kick model leaves out.

## Run

`examples/loco_closed_loop.py --facility maxiv_r1|bessyii --control sim|tango|epics`.

## To do

From the LOCO review (`docs/loco_review_minutes_01.pdf`): qualifying the
control system interface (step 0); other observables (phase advance). Also: BESSY II insertion devices / wavelength
shifters as groups, dispersion column in the fit (weighted, one χ²), BPM
coupling, kick inside thick host magnets (exact transfer through the
element).
