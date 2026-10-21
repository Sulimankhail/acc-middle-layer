# acc-middle-layer

Accelerator applications (orbit response, LOCO, tune correction; next:
BBA) on the digital-twin patterns -- command and measurement execution,
Liaison Manager, Translation Service, Command Rewriter (Sulaiman Khail,
Schnizer, EuroPLoP 2025, https://doi.org/10.1007/978-3-032-19154-0_5). The
same application drives a real machine, its dt4acc twin, or an in-process
simulation; only the control-system layer differs.

```
src/acc_middle_layer/
  core/       commands, engines, views, data models, ControlSystem protocol
  control/    tango, epics, sim
  facility/   maxiv_r1 (Tango), bessyii (EPICS)
  apps/       response -> steerer_response, rf_response -> loco/ (README); tune
examples/     entry points per facility
docs/architecture.md
```

Small apps produce data models; bigger apps are built from them and
consume the models (LOCO measures with `steerer_response` and
`rf_response`, then fits offline). Every produced artefact is a pydantic
model saved as JSON.

## Install

```bash
pip install -e ".[model,sim,test]"     # + ".[tango]" / ".[epics]" for a control system
```

Needs dt4acc-lib (patterns), and for a facility its generated setup
(MAX IV R1: dt4acc `custom_facility/maxiv_r1`) and lattice
(`DT4ACC_LATTICE_FILE`).

## Try it

```bash
python examples/loco_closed_loop.py --facility maxiv_r1 --control sim --steerers 4 --rf-step 500
python examples/loco_closed_loop.py --facility bessyii  --control sim
python examples/tune_correction.py   --facility bessyii  --control sim
```

## Tune correction

`apps/tune`: the facility's tune knobs (supplies of a family moved together
by a relative step, I0 (1 + k)) -> `TuneResponse` (dq/dk, measured through
the Measurement Execution Engine) -> `TuneCorrection` (k = pinv(M) Δq,
iterated to a tolerance). `examples/tune_correction.py` runs nominal ->
errors on every quadrupole supply (2e-3 rms) -> response -> correct.

| facility | knobs | control | condition | off target after errors | after correction |
|---|---|---|---|---|---|
| BESSY II | Q3, Q4 (19 + 19 supplies, MML's tune correctors) | sim | 2.1 | 1.5e-3 / 1.2e-2 | 1e-7 / 1.6e-5 (1 step) |
| BESSY II | Q3, Q4 | dt4acc twin, EPICS (z3) | 2.1 | = sim | = sim, to all digits |
| MAX IV R1 | SQFI, SQFO (1 + 6 supplies), interim | sim | 71.6 | 2.4e-2 / 1.9e-2 | 1.2e-5 / 1.8e-5 (2 steps) |

MAX IV R1: MML's tune correctors are SQFO and PFS (the dipoles' pole-face
strips, the vertical knob); PFS is not in the twin yet (MML computes it in
`getPFSonline`), so SQFI + SQFO are used meanwhile -- both focus
horizontally, their responses are nearly parallel (condition ~70). Results in
`results/<facility>/tune_<control>`.
