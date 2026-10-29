# LOCO meeting, 30 October 2026

Where LOCO in acc-middle-layer stands after the review of 9 December 2025
([minutes](loco_review_minutes_01.pdf)) and the session on the BESSY II twin of
28 October ([notes](loco_session_2026-10-28.md)), and what is still to decide.

## Architecture

The layers (apps, facility, control, core, dt4acc-lib) and LOCO stage by stage
as data models are drawn in [architecture.md](architecture.md). In short: one
code drives the machine and its dt4acc twin; only the control-system layer and
the facility data differ. The Liaison Manager, Translation Service and Command
Rewriter come from dt4acc-lib, the library the twin runs on, with the same
generated tables, so a command means the same in the analysis and in the twin.
Every result is a data model saved as JSON; fitting never changes the machine,
applying a fit is a stage of its own. Details: [apps/loco/README.md](../src/acc_middle_layer/apps/loco/README.md).

## From the 9 December review

| asked for | now |
|---|---|
| fine control of the fit parameters per step; fit options | fit plans in stages; groups by key or kind; BPM and steerer gains switched separately; iterations, λ, `ftol`, `rtol`, `atol`, SVD cut, bounds per group — **done** |
| short waits; import the Jacobian and the model | a Jacobian (M(p), dM/dp) computed once, saved, loaded and checked against the measurement; it may cover more groups than a stage fits — **done** |
| BPM noise as weights, not only as one number | noise measured per BPM and plane, used as each BPM's weight; stuck and noisy BPMs listed — **done** |
| data inspection, malfunctioning devices, an incomplete model | residuals per BPM and steerer, outliers, parameter errors and their correlation, sensitivity, dispersion, response maps and 3D plots — **done** |
| step 0: qualify the communication with the machine | per actuator: readback, response and settle times, restore; suggested settle parameters — **done** |
| other observables (phase advance), non-linear effects | not yet |

## On the BESSY II twin, 28 October

LOCO step by step on the BESSY II twin over EPICS: all 48 + 64 steerers at
20 µrad, the RF at ±200 Hz, `stable` 1 s (about 8 minutes per measurement).

| case | injected | after the fit or correction |
|---|---|---|
| fit, 54 quadrupole supplies | 1.73e-3 rms | fitted − injected 6.3e-5 |
| β-beat after the correction (x / y) | 6.58 % / 2.63 % | 0.010 % / 0.004 % |
| fit, 16 skew quadrupoles (CQS) | 0.55 A rms | fitted − injected 4e-4 A |
| vertical dispersion after the coupling correction | 158 nm/Hz rms | 0.12 nm/Hz |
| fit time, fixed instead of recomputed Jacobian | 94 s | 22 s, same result |

The remaining error is the method's own floor: the fit model applies a
steerer's kick outside its host sextupole, while on BESSY II the steerers and
the skew quadrupoles are windings on the sextupoles.

## To decide

From the session notes, grouped. Nothing here is implemented yet unless marked.

**Fit method**

* Model the kick inside the thick host magnet: it sets the floor of both the
  normal and the coupled fit.
* Gains absorb part of that floor and bias the quadrupoles (3.4 × more accurate
  without gains on the twin): lower the floor, or constrain the gains as
  `loco.m`'s options do.
* Stage order: gains alone first was the wrong order here. Which order is used
  on the machine?
* Fixed Jacobian as the default (same result, 4 × faster)?
* Stop on `ftol` rather than after a fixed number of iterations.
* Dispersion and vertical dispersion as fit columns.

**Results and diagnostics**

* Report the fit floor with every result, so a remaining error below it is not
  taken for real.
* Outlier rule: compare within a plane or family, not against the median of all
  steerers.
* Parameter errors need measured BPM noise; say so when the error scale is far
  from 1.

**Correction**

* Correcting coupling also applied the coupled fit's spurious quadrupole errors
  (2.6e-4): correct only the groups asked for, or fit skew alone when the
  quadrupoles are known good.

**Twin and measurement**

* The BESSY II skew quadrupoles (CQS) in the twin — **dt4acc PR #70**.
* The BESSY II translation service uses Bρ = 5.4 instead of 5.672: its
  conversions are 5 % off MML's.
* Settle parameters: the twin updates once, within 0.4 s of a write; a shorter
  `stable` cuts the measurement time.
* Live view of a running measurement: which actuator, progress.

## Still to run on the twin

From the session's list: the reference (the design twin fitted: the method's
floor), errors on individual magnets (fit by supply vs by magnet), a "missing
element" for the diagnostics.
