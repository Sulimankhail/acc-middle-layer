# acc-middle-layer: architecture

An accelerator middle layer built on the patterns of
W. Sulaiman Khail, P. Schnizer, *Patterns for Operating and Interacting with
Digital Twins*, EuroPLoP 2025, LNCS 16493, pp. 94–114
(https://doi.org/10.1007/978-3-032-19154-0_5). The same code drives a real
machine and its dt4acc twin; only the control-system layer and the facility
data differ.

## The patterns, and where they live

| pattern (paper) | here |
|---|---|
| update primitive `update(dev_id, prop_id, value)` | `Command` / `ReadCommand` from dt4acc-lib (shared with the twin) |
| Liaison Manager (design ↔ device ids, `forward` / `inverse`) | dt4acc-lib `LiaisonManager`, built per facility from generated tables |
| Translation Service (`TranslationObject` by `ConversionID`) | dt4acc-lib translation objects (linear, excitation curves) |
| Command Rewriter (design-view plan → device-view plan) | dt4acc-lib `CommandRewriter`; `core.views` uses it |
| Command Execution Engine (linear sequence, stop / ignore) | `core.engine.CommandExecutionEngine` |
| Measurement Execution Engine (steps → event documents) | `core.engine.MeasurementExecutionEngine` |

dt4acc-lib is used, not copied: the twin and this layer must agree on what a
command means. The Liaison Manager and Translation Service tables of a
facility are the generated ones the twin runs on.

## Layers

```
apps/        what a physicist runs: orbit response, LOCO, tune correction, (BBA)
             -- written against commands and event documents only
facility/    per facility: managers, device families (yellow pages), BPM /
             orbit addressing, step sizes, units
control/     per control system: tango, epics, sim -- implement ControlSystem
core/        commands, engines, views, the ControlSystem protocol; no
             control-system code, no facility code
```

Dependencies point downwards only: `apps` → `facility` → `control` → `core`.
An app never imports PyTango or an EPICS client; a control system never knows
a facility.

### ControlSystem (core.control)

The update primitive, asynchronously:

* `read(cmd) -> value` and `update(cmd)` for one device property;
* `settle(observable)`: return once a derived quantity (the orbit) reflects
  the last updates -- for the twin: *changed and then stable* for longer
  than its recalculation period; for a machine: the BPM integration time.

Device access goes straight onto these calls (PyTango asyncio, CA / PVA).
No ophyd-async in the core: on the twin its client polling competed with
writes for the device lock, its change-event subscription did not deliver,
and cached reads hid fresh values. A bluesky adapter can sit on top of the
event documents if wanted.

### Engines (core.engine)

* `CommandExecutionEngine`: executes a linear `CommandSequence` (each step a
  `TransactionCommand`), `stop` or `ignore` on error, resolves `delta_<prop>`
  against a reference read first, and logs every executed command.
* `MeasurementExecutionEngine`: per step update → settle → read detectors,
  emitting one event document per step (step index, the command as given and
  as executed, detector readings, timestamps). Acquisition only; analysis
  reads the documents.

### Views (core.views)

A plan may be written in the design view (lattice element, property) or the
device view (power supply, current). `to_device_view` rewrites it with the
Command Rewriter; the measurement stores both.

## Applications

* `apps.orm`: the orbit response plan (each steerer −Δ, +Δ, back) and its
  matrix from the event documents;
* `apps.loco`: LOCO (Safranek 1997, MML `loco.m`): linear 6D fixed-RF
  response model from one `find_m66`, Levenberg–Marquardt with SVD on
  parameter groups (power supplies via the Liaison Manager), BPM and steerer
  gains; one χ² for the step and the acceptance test.

## Facilities

* `maxiv_r1` (Tango): devices in the twin's device view -- power converters
  drive the magnets through the liaison and excitation curves;
* `bessyii` (EPICS, p4p over PVA): devices from dt4acc's BESSY II twin
  (device database, liaison tables, 6D lattice); PVs `{prefix}:{supply}:set`,
  orbit `{prefix}:beam:orbit:x|y`; steerers are kicks on host sextupoles.
