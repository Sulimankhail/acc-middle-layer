# acc-middle-layer

Accelerator applications (orbit response, LOCO; next: tune correction,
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
  apps/       response -> steerer_response, rf_response -> loco/ (README)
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
```
