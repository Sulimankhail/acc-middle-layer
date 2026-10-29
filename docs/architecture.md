# acc-middle-layer: architecture

An accelerator middle layer built on the patterns of
W. Sulaiman Khail, P. Schnizer, *Patterns for Operating and Interacting with
Digital Twins*, EuroPLoP 2025, LNCS 16493, pp. 94–114
(https://doi.org/10.1007/978-3-032-19154-0_5). The same code drives a real
machine and its dt4acc twin; only the control-system layer and the facility
data differ.

## Overview

```mermaid
flowchart TB
    subgraph APPS["apps"]
        direction TB
        subgraph SMALL["small apps: one data model each"]
            RESP["response<br/>(actuator response)"]
            SR["steerer_response<br/>→ OrbitResponse"]
            RF["rf_response<br/>→ Dispersion"]
            NOISE["bpm_noise<br/>→ BpmNoise"]
            QUAL["qualify<br/>→ Qualification"]
            TUNE["tune<br/>→ TuneResponse, TuneCorrection"]
        end
        subgraph LOCO["loco"]
            LM["measure"]
            LG["groups<br/>(by supply, by magnet, skew)"]
            LMOD["model<br/>(GroupModel, OrmModel)"]
            LFIT["fit + run<br/>(LM, stages, Jacobian)"]
            LDIAG["diagnostics"]
            LCOR["correct"]
            LPLOT["plots"]
        end
        RESP --> SR
        RESP --> RF
        SR --> LM
        RF --> LM
        NOISE --> LM
    end

    subgraph FAC["facility"]
        BASE["base: FacilitySetup<br/>(steerers, BPMs, orbit, RF, tune, families)"]
        BESSY["bessyii (EPICS)"]
        R1["maxiv_r1 (Tango)"]
    end

    subgraph CTRL["control"]
        EPICS["epics<br/>(p4p, PVA)"]
        TANGO["tango<br/>(PyTango asyncio)"]
        SIM["sim<br/>(in-process twin)"]
    end

    subgraph CORE["core"]
        PROTO["control: ControlSystem<br/>read · update · settle"]
        ENG["engine: Command- and<br/>MeasurementExecutionEngine"]
        VIEWS["views: design ↔ device view"]
        DEVV["device_values"]
        MODELS["models: pydantic data models<br/>(every artefact saved as JSON)"]
    end

    subgraph LIB["dt4acc-lib"]
        LIAISON["LiaisonManager"]
        TRANS["TranslationService"]
        REWR["CommandRewriter"]
        PYAT["PyATAcceleratorSimulator"]
    end

    TWIN[("dt4acc twin<br/>EPICS / Tango IOC")]
    MACHINE[("the machine")]

    APPS --> FAC
    APPS --> CORE
    FAC --> CTRL
    FAC --> LIB
    CTRL --> CORE
    CORE --> LIB
    SIM --> PYAT
    LMOD --> SIM
    EPICS -.->|"CA / PVA"| TWIN
    TANGO -.->|"Tango"| TWIN
    EPICS -.->|"same PVs"| MACHINE
    TWIN --> LIB
```

`apps`: what a physicist runs, written against commands and data models only;
`facility`: per facility (managers, families, BPM / orbit addressing, units);
`control`: per control system, each implementing the `ControlSystem` protocol;
`core`: commands, engines, views, data models -- no control system and no
facility code; dt4acc-lib: shared with the twin.

Dependencies point downwards only. The twin runs on the same dt4acc-lib
Liaison Manager, Translation Service and tables as the layer that drives it,
so a command means the same on both sides; the in-process sim (`control.sim`)
is that twin without a control system, for tests and for the LOCO model.

## LOCO as data

Every stage reads and writes data models (`core.models`, JSON); stages 2–4 and
the inspection run offline from the saved files.

```mermaid
flowchart LR
    CS[("control system<br/>twin or machine")]

    subgraph S0["0 · qualify"]
        Q["Qualification<br/>ActuatorCheck per actuator<br/>suggested stable / timeout"]
    end
    subgraph S1["1 · measure"]
        BN["BpmNoise<br/>σ per BPM"]
        MR["MeasurementRun<br/>event per step"]
        OR["OrbitResponse"]
        DI["Dispersion"]
        LME["LocoMeasurement"]
    end
    subgraph S2["2 · model"]
        PG["ParameterGroup[]<br/>supply · magnet · skew"]
        LJ["LocoJacobian<br/>M(p), dM/dp"]
    end
    subgraph S3["3 · fit"]
        PLAN["LocoFitPlan<br/>FitStage[] + FitOptions"]
        LR["LocoResult<br/>p, gains, χ², stages"]
    end
    subgraph S3B["3b · inspect"]
        LD["LocoDiagnostics<br/>residuals, outliers,<br/>errors, correlation"]
        PNG["plots"]
    end
    subgraph S4["4 · correct"]
        COR["Correction"]
    end
    CAMP["LocoCampaign<br/>states: nominal → errors → corrected"]

    CS --> Q
    CS --> BN
    CS --> MR
    MR --> OR
    MR --> DI
    OR --> LME
    DI --> LME
    BN --> LME
    OR --> LJ
    PG --> LJ
    PLAN --> LR
    LJ --> LR
    OR --> LR
    BN -->|"weights"| LR
    LR --> LD
    DI --> LD
    LD --> PNG
    LR --> COR
    COR -->|"writes the supplies"| CS
    LR --> CAMP
    COR --> CAMP
```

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

Small apps, each producing its own data model, and bigger apps built on them:

* `apps.response`: the generic actuator response (each actuator −Δ, +Δ,
  back; central differences from the event documents); `steerer_response`
  (→ `OrbitResponse`) and `rf_response` (→ `Dispersion`) are it with the
  facility's steerers / RF and orbit;
* `apps.bpm_noise`: the orbit read N times with nothing changed (→ `BpmNoise`,
  σ per BPM and plane, stuck and noisy BPMs);
* `apps.qualify`: the control system interface qualified before a long
  measurement (→ `Qualification`: per actuator readback, response, settling,
  restore; suggested settle parameters);
* `apps.tune`: tune response to knobs and tune correction;
* `apps.loco`: LOCO (Safranek 1997, MML `loco.m`): stage 1 measures with the
  small apps; parameter groups (power supplies, magnets, skew supplies) via
  the Liaison Manager; the model is the facility's lattice as an in-process
  twin (linear 6D fixed-RF response from one `find_m66`); Levenberg–Marquardt
  with SVD, BPM and steerer gains, one χ² for the step and the acceptance
  test; fit plans in stages with options and bounds, a fixed or recomputed
  Jacobian, BPM noise as weights; diagnostics and plots; the correction as a
  separate stage (fitting never changes the machine). See
  `apps/loco/README.md`.

## Facilities

* `maxiv_r1` (Tango): devices in the twin's device view -- power converters
  drive the magnets through the liaison and excitation curves;
* `bessyii` (EPICS, p4p over PVA): devices from dt4acc's BESSY II twin
  (device database, liaison tables, 6D lattice); PVs `{prefix}:{supply}:set`,
  orbit `{prefix}:beam:orbit:x|y`; steerers are kicks on host sextupoles.
