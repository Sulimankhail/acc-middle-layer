# LOCO on the BESSY II twin, working session 28 October 2026

Participants: Beñat Alberdi Esuain, Waheedullah Sulaiman Khail (Claude taking notes).

Goal: run LOCO (acc-middle-layer) step by step on the BESSY II twin (dt4acc,
EPICS) on a workstation; note what we discuss; decide afterwards what to
implement or change.

## Setup

* twin: BESSY II storage ring, dt4acc `dev/main` (ring PVs as before #66:
  `<supply>:set`, `<magnet>:Cm:set`, ...), from the container image
  `pyat-as-twin-softioc.sif` (pyat-softioc-digital-twin, `dev/feature/bessyii-injection`)
* EPICS on loopback, own ports, PV prefix `BLOCO` (does not touch other twins)
* LOCO client: acc-middle-layer `dev/feature/loco-review`, run with the
  image's Python (it has p4p) and acc-middle-layer's source on the path
* state of LOCO: fit options / staged plans, fixed Jacobian (save / load),
  BPM noise weights, diagnostics + plots (items 1-4 of the 9 December review);
  control system qualification (step 0) written, not committed

## Steps

| # | step | what we did | result |
|---|---|---|---|
| 1 | start the twin | BESSY II ring alone (not the injection twin: LOCO needs only the ring; the injection twin recomputes the hand over and tracking after every steerer step). Claude started one, prefix `BLOCO`, loopback | up in 4 s; `Q1PDR:set` 205.795 A, `Q1M1D1R:Cm:set` 2.43638, tunes 17.848 / 6.727, orbit served |
| 2 | qualify the interface (step 0) | `examples/qualify_control.py`: 2 steerers per plane, the RF (+200 Hz), 1 quadrupole supply (-0.1 %); poll 0.2 s, stable 3 s | 6 / 6 ok: setpoints read back, the orbit changed within 0.4 s in one update and stayed, restored; 41 s |
| 3 | errors + response measurement | 2e-3 rms relative errors on the 54 quadrupole supplies (seed 1; design currents saved first), all 48 + 64 steerers at 20 urad, RF +-200 Hz, `stable` 1 s (new `--stable` / `--timeout` options in `examples/loco_closed_loop.py`), then fit + diagnostics | tunes 17.8481 / 6.7268 -> 17.8466 / 6.7152 with the errors; 16:23-16:32 (measurement ~8 min, 6.5 s per steerer; fit 1.5 min) |
| 4 | results | `step3_errors/loco_result.json`, `loco_diagnostics.json`, `plots/` | fitted - injected 6.28e-5 rms (injected 1.73e-3), chi2/N 73 -> 8e-6 in 6 iterations: the same to all digits as the in-process sim |
| 5 | refits of the step 3 measurement (offline) | A recompute (as step 3), B fixed Jacobian, C staged (gains; supplies with gains fixed +-2 %; all), D no gains, E by magnet (145) with a fixed Jacobian; beta beat of the fitted vs the true (injected) model | see the table below, `step5_refits/comparison.png` |
| 6 | correct with fit A, measure and fit again | LOCO stage 4: each supply / (1 + fitted error); the errors left on the twin = currents vs the design currents saved in step 3; then the same measurement and fit as step 3 | 16:48-16:58; errors on the twin 1.73e-3 -> 6.29e-5 rms (= fit A's error); beta beat on the twin 6.58 % / 2.63 % -> 0.010 % / 0.004 %; the new fit sees 0.0006 % / 0.0007 %; tunes back at design (17.8483 / 6.7275) |
| - | skew quadrupoles into the twin | dt4acc `dev/feature/bessyii-skew-quadrupoles`: 16 CQS from MML (magnets.yaml, power_converters.yaml, device database; generator: yellow pages family, liaison to the host sextupole's A2, the CQS conversion 0.2071 m^-2/A x brho), tables regenerated (only additions), PV list 2246 -> 2358, tests 24 passed; twin restarted at design | `CQS3P1T1R` 1 A + HS4P2D1R 0.5 A: y orbit 0 -> 1.2 mm rms, tunes 17.8497 / 6.7361; back to 0 |
| 10 | coupling | errors on the 16 CQS supplies only (0.5 A rms, seed 2), quadrupoles at design; measured as step 3; fit 54 quadrupole + 16 skew supplies (70 groups) + diagnostics | 17:14-17:24; tunes 17.8481 / 6.7268 -> 17.8688 / 6.6759 with the skew errors; all 16 skew errors found: fitted - injected 3.9e-4 A rms (injected 0.55 A); chi2 6588 -> 8.5e-4 in 6 iterations (still falling) |
| 11 | correct the coupling, measure again | fit 10 applied (quadrupoles relative, skew supplies minus the fitted A), measured as before, fit 70 groups, 8 iterations; off-diagonal response and vertical dispersion before / after | 17:29-17:40; skew errors on the twin 0.547 -> 3.9e-4 A rms; coupled response y/x from horizontal steerers 0.43 -> 1.3e-4, x/y from vertical 0.54 -> 1.6e-4; vertical dispersion 158 -> 0.12 nm/Hz rms; tunes back to design 17.8481 / 6.7268; but the quadrupoles now 2.6e-4 rms off design (were 1.7e-6): the coupled fit's spurious quadrupole values were applied too; the new fit: skew left found to 1.4e-7 A, quadrupoles 7.4e-5 |
| - | live orbit plot | `examples/live_orbit.py` on the desktop (system Python: p4p, matplotlib); a steerer kick HS4P2D1R 0.5 A for 6 s as a demo | |

## Discussion

* Which twin: the ring alone for LOCO. The injection twin's ring PVs are the same, but each change also recomputes the transfer line hand over (slower per step). Two twins with the same prefix on the same network clash: own prefix (`DT4ACC_PREFIX`) or loopback ports.

* What the plot shows during step 3: quadrupole errors hardly move the orbit (beam through the quadrupole centres), the tunes in the title show them; each steerer's bump -step / +step / back, ~1 s each.
* A BESSY II steerer step changes the horizontal tune slightly (17.8466 -> 17.8459 at +step of HS4P2D1R): the steerers are windings on the sextupoles, the kick moves the orbit through them (feed-down). The fit's thin-kick model leaves this out: part of the BESSY II fit floor (~5e-5).

* Step 4 results, what we saw:
  * every fitted supply error on the injected one (`parameters.png`);
  * residuals (no BPM noise on the twin): the model's floor, a few nm per unit, almost all on the 48
    horizontal steerers (4-8 x the vertical ones) -- the kick inside the thick host sextupole that the
    thin-kick model leaves out (also the horizontal tune shift seen in step 3);
  * the outlier rule (> 3 x the median of all steerers) flags 46 of 48 horizontal steerers: the median is set
    by the vertical ones, a whole class systematically higher is not a malfunction -- misleading;
  * error bars meaningless on a noise-free twin: error scale 0.0029 (the 1 um weight is far above the twin's
    zero noise);
  * dispersion measured = model in x at every BPM; zero in y (no coupling, no skew errors in the twin);
  * correlation Q3PT3R / Q3PT4R +1.00: by supply, several supplies of the Q3 / Q4 families are not separable.

* Step 5, the step 3 measurement fitted five ways (all reproduce the injected beta beat 6.58 % / 2.63 %):

  | variant | fitted - injected rms | chi2/N end | beta fitted vs true x | time |
  |---|---|---|---|---|
  | A recompute (as step 3) | 6.28e-5 | 8.15e-6 | 0.0041 % | 94 s |
  | B fixed Jacobian | 6.44e-5 | 8.15e-6 | 0.0042 % | 22 s |
  | C staged (gains; supplies, gains fixed, +-2 %; all) | 6.55e-5 | 8.14e-6 | 0.0041 % | 190 s |
  | D no gains | 1.84e-5 | 1.43e-5 | 0.0021 % | 93 s |
  | E by magnet (145), fixed Jacobian | 1.24e-4 | 7.36e-6 | 0.0063 % | 48 s |

  * B: same result, 4 x faster (with the Jacobian computed once).
  * C: no gain, twice as long; gains alone first absorb part of the quadrupole errors, the next stage (gains
    fixed) pushes PQIT6R onto its +-2 % bound; only the last stage (everything) repairs it -- gains first is
    the wrong order here.
  * D: 3.4 x more accurate with a higher chi2: the twin has no gain errors; with gains on, their 336 free
    parameters absorb part of the model floor (kick inside the sextupoles) and bias the quadrupoles a little.
    Lowest chi2 is not the most accurate fit. On the machine the gains are needed -> the model floor matters.
  * E: by magnet less constrained (145 parameters for errors on 54 supplies): larger parameter error, lowest chi2.

* Step 6: the correction is as good as the fit (96 % of the error removed, beta beat 650 x lower in x). What
  is left (6.3e-5) is below the method's floor: the second fit's error against it (7.4e-5) is as large as the
  leftover, and it reports 0.0006 % beta beat where the twin has 0.010 %. A second correction would not help;
  lowering the model floor would (thick host kick).

* Coupling (point 10 of the list after step 6): the BESSY II twin has no skew quadrupoles (device database:
  145 quadrupoles, 112 sextupoles, 112 steerers; no skew family in the yellow pages; the liaison drives no skew
  component). No SkewFit on the twin as it is. Coupling can be made with vertical sextupole offsets
  (`<sextupole>:y:set`, feed-down = skew quadrupole field).
  Correction: the skew quadrupoles ARE in the lattice -- MML family CQS, 16 magnets (`CQS3M1T1R`, ...), each its
  own supply (`CQS3P1T1R:set`, ...), 0.2071 m^-2 per A at the design energy, range +-1.5 A; windings on 16
  sextupoles (lat2db marks them `Skew='CQ'`, PolynomA[1] = 0). They were left out when the twin's tables were
  generated (scripts/bessyii/create_managers_input.py): no device entries, no liaison, no PVs. dt4acc-lib can
  drive a sextupole's skew component (A2) already.
* BESSY II translation service runs with brho 5.4 ("Todo: use correct brho"), the lattice is at 1.7185 GeV
  (brho 5.672) and the tables were built for 5.672: every quadrupole / steerer conversion is ~5 % off MML's
  (current -> K 5 % high). Self-consistent, so LOCO on the twin is not affected; the twin's currents are 5 %
  low against the machine's.

* Point 10, coupling with the skew quadrupoles:
  * every CQS supply's error found within 0.001 A (e.g. CQS3P2T4R -1.2169 / -1.2166 A);
  * the off-diagonal blocks of the response (x from vertical, y from horizontal steerers), empty in step 3, are
    there and fitted;
  * vertical dispersion (up to +-0.3 um/Hz, design 0) is reproduced by the fitted model at every BPM although
    dispersion is not in the fit: an independent check;
  * coupling raises the floor: the quadrupole supplies (at design) come out with 2.6e-4 rms spurious errors
    (6e-5 without coupling; model at truth 3.1e-4 vs 7e-5); the residual sits on the vertical steerers wound on
    the same sextupoles as the CQS (S3M1T1R carries VS3M1T1R and CQS3M1T1R): the thin kick misses the kick
    through its own host's skew field;
  * chi2 still falling after 6 iterations: more iterations (cheap with a fixed Jacobian).

## To decide later (implement / change)

* correcting coupling: the coupled fit's spurious quadrupole errors (2.6e-4) were applied with the skew correction and put the quadrupoles off design; options: correct only the groups asked for (skew only, a `kinds` choice in correct.apply), or fit skew only when the quadrupoles are known good (a staged plan)
* dispersion (and vertical dispersion) in the fit: here it already agrees with the fitted model -- as a fit column it would constrain the skew errors further
* the steerer kick inside its host with the host's skew and normal field (thick element): the floor of both the normal (step 4) and the coupled (point 10) fits
* default iterations / stopping: stop on ftol, not after 6 iterations
* the magnet PV list says `x:set` / `y:set` act for the skew quadrupoles (and steerers): they have no offset in the liaison (no effect); the list should say so
* BESSY II skew quadrupoles (CQS, 16) into the twin: device data, liaison / translation (0.2071 m^-2/A at the design energy), yellow pages family, PV list; the data is in MML's AO
* BESSY II translation service brho: 5.4 -> 5.672 (1.7185 GeV); check every conversion against MML
* report the fit floor with every result (e.g. from a fit of the design twin, step 7), so that a remaining error below it is not taken for real
* default fit: fixed Jacobian (B) for speed? (same result here, 4 x faster); recompute when far from the start point
* gains: when they can absorb the model floor, fitting them biases the quadrupoles (D vs A) -- reduce the floor (thick host kick) or constrain the gains (prior / penalty, as loco.m's options)
* staged plans: gains-only first is the wrong order on this problem (C); which order does Beñat use on the machine?
* outlier rule: compare within a plane / family (or against the model floor), not against the median of all steerers / BPMs
* parameter errors on a twin: needs measured BPM noise (item 3) or a realistic sigma given explicitly; say so in the diagnostics when the error scale is far from 1
* model: kick inside thick host magnets (BESSY II steerers on sextupoles) -- the horizontal floor
* settle parameters: the EPICS twin updates the orbit once, within 0.4 s of a write (2 polls of 0.2 s); `stable` 3 s is far more than needed here: a shorter `stable` cuts the response measurement time (qualification's suggestion: timeout 6 s; no gap between updates seen, so no stable suggested -- the suggestion needs a rule for a single update)
* live view of a running measurement (orbit plot now; which actuator is moving, progress?)
