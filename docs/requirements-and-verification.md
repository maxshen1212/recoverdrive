# Requirements, verification and assurance (report text)

Source text for the report sections that answer the course requirements in `REQUIREMENT.md`: formal requirements,
test generation by falsification, formal reasoning, and an assurance strategy. Every number comes from a generated
file:
- `report_figures/requirements.md` (`scripts/check_requirements.py`)
- `report_figures/formal.md` (`scripts/verify_logic.py`)
- `outputs/falsify/*/summary.md` (`scripts/falsify_nuscenes.py`, `scripts/falsify_carla.py`)
- `report_figures/results_2026-11-21.{md,json}` (`scripts/make_results_figures.py`)

Phase B (GPU campaigns, replays with the VLM, CARLA) finished on 2026-11-21; the run log is
`docs/superpowers/runs/2026-11-21-finish-and-vlm-variants.md`.

Labels (renamed on 2026-11-24 so that no prefix is used twice; older outputs use A1–A4, S1–S7 and C1–C6):

| Prefix | Meaning |
|---|---|
| C1–C4, L1, L2, L4, A1–A3 | Injected faults: camera, LiDAR, agent (the VLM) |
| R1–R6 | Formal requirements (STL) |
| AS1–AS4 | Assumptions under which the requirements are stated |
| SH1–SH7 | Proven or refuted properties of the safety shield |
| RC1–RC6 | Proven properties of the recovery controller |
| G, ST, CX, AS5, Sn | Assurance-case nodes: goal, strategy, context, assumption, solution (evidence) |

## Requirements (report Section 3.3)

We state the requirements in Signal Temporal Logic (STL) over discrete steps of 0.5 s (nuScenes keyframes at 2 Hz;
CARLA runs perception every 0.5 s). The signals are:
- `a`: the rank of the monitor's action (continue 0, slow down 1, stop 2).
- `need`, `allow`: the ranks of the least and the most cautious acceptable action for the true situation (design spec §5.2).
- `fault`, `fault_s`: whether a fault is active, overall and on sensor s.
- `iso_s`: whether sensor s is isolated.
- In CARLA only: speed, time-to-collision (TTC), and the gap to the hazard.

| ID | Requirement | STL |
|---|---|---|
| R1 | No missed fallback: when the situation needs caution, the action is cautious enough within one step | G( need ≥ 1 → F[0,1] (a ≥ need) ) |
| R2 | No unnecessary fallback | G( a ≤ allow ) |
| R3 | Recovery: back to "continue" within 2 steps after a fault ends | G( fault_end → F[0,2] (a = continue ∨ fault) ) |
| R4 | Front-camera fault: slow to ≤ 3.06 m/s within 3 s (CARLA) | G( front_onset → F[0,6] (speed ≤ 3.06) ) |
| R5 | TTC below 2 s: stop within one step; no collision (CARLA) | G( (TTC < 2 → F[0,1] (a_applied = stop)) ∧ gap ≥ 0 ) |
| R6 | No sensor is restored while it is still faulty | G( (fault_s ∧ iso_s) → X (iso_s ∨ ¬fault_s) ), for every sensor s |

**Assumptions:**
- AS1: at most one sensor fault at a time.
- AS2: calibration and timestamps are correct.
- AS3: a camera can be cross-checked only when at least two LiDAR-confirmed objects (≥ 5 points, within 50 m) project
  into it.
- AS4: LiDAR objects come from ground-truth boxes, an oracle detector.

The requirements go beyond reach-avoid:
- R1 and R2 together bound the action from both sides, so the monitor must be neither too permissive nor too cautious.
- R1, R4 and R5 are bounded-response properties.
- R3 is a recovery (liveness) property, and R6 a stability property of the isolation logic.

We use the quantitative semantics of STL. Robustness is positive when a requirement holds and negative when it is
violated; its size says by how much. Integer and Boolean signals are compared at half steps, so a violation by one
action level has robustness −0.5. Obligations whose time window runs past the end of a log are dropped rather than
counted as violations.

## Verification and falsification (report Section 6.4)

### Formal verification of the safety logic

The shield and the recovery controller have finite input domains once the sensors are fixed. We therefore verify them
by exhaustive enumeration: every case is run through the real Python functions. There is no hand-written model, so
nothing can drift between model and code.

| Property | Statement | Cases | Result |
|---|---|---|---|
| SH1 | Assume-guarantee: a single fault that is detected and isolated correctly leads to an acceptable action | 77 | holds |
| SH2 | Isolating more sensors never makes the action less cautious | 19,683 | holds |
| SH3 | With no front perception (front camera and LiDAR both isolated), the shield stops | 64 | holds |
| SH4 | Unresolved leads to stop; healthy leads to continue | 512 | holds |
| SH5 | TTC < 2 s leads to stop, whatever the monitor chose | 15 | holds |
| SH6a | Without correct detection: any outcome on a clean frame is acceptable | 257 | fails (false alarm) |
| SH6b | Without correct detection: "healthy" on a fault frame is acceptable | 1 | fails (missed C1 → continue) |
| SH7 | On a fault frame, isolating any single sensor, even the wrong one, gives an acceptable action | 608 | holds |

SH1 and SH6 split system safety into two parts:
- **The shield, proven correct (SH1):** if the monitor detects the fault, the action is acceptable.
- **The monitor's detection, measured:** without correct detection, the guarantee breaks, both on false alarms (SH6a)
  and on missed faults (SH6b). The counterexample of SH6b, a front camera showing the rear view reported as healthy, is
  exactly the failure that caused the collisions of the unmonitored car in CARLA.

SH7 adds a less obvious result: naming the wrong sensor is never unsafe on its own. Any single isolation leads to
slowing down, and slowing down is acceptable on every fault frame. Detection, not attribution, is what safety depends
on.

For the recovery controller, we explored every reachable state with the frozen settings (τ = 0.6). The sensors were
two front sensors (front camera, LiDAR) and two non-front cameras. The controller never looks at sensor names, and
the shield only checks membership in the front set, so these four sensors cover every role combination of the seven.

The controller has 568 reachable states and 172,672 transitions, and all six properties hold:
- RC1: a confident fault isolates the sensor in the same step.
- RC2: a sensor suspected in two consecutive steps is isolated.
- RC3: an isolated sensor that is neither flagged nor suspected is restored.
- RC4: when the VLM gives no valid answer, the controller isolates it.
- RC5 and RC6: "degraded" and "healthy" are only reported when they are consistent.

As a sanity check, switching off re-observation makes RC2 fail with a counterexample.

### Requirements on the logged runs

R1–R6 are checked on every logged run: 120 test-split runs per method, and 72 CARLA runs. With no grace step, R1
flags exactly the frames that the E2 metric counts as missed fallbacks, for every method (Ours-full: 256 of 4,830
frames). This confirms that the STL encoding and the metric agree.

| Method (nuScenes test) | R1 runs ok | R2 runs ok | R3 runs ok | R6 runs ok | R6 violation rate |
|---|---|---|---|---|---|
| B0 (no monitor) | 37/120 | 120/120 | 120/120 | 120/120 | 0.000 |
| B3 (self-refine) | 108/120 | 0/120 | 12/120 | 120/120 | 0.000 |
| Checks-only | 82/120 | 8/120 | 112/120 | 87/120 | 0.014 |
| Ours-full | 82/120 | 7/120 | 112/120 | 86/120 | 0.014 |

- R1 and R2 restate the fallback results as specifications. B3 avoids missed fallbacks by being cautious everywhere,
  so it violates R2 in every run.
- R6 is violated only by the monitors that isolate sensors: in 1.4% of obligations, an isolated sensor is restored
  while its fault is still active. This happens when the faulty camera loses its reference objects (assumption AS3).
- **CARLA:** Ours-full meets R2, R4 and R5 in every run, and B0 collides in 7 of 12 faulty runs (R5).
  - R6 fails in 2 of the 12 C1 runs of Ours-full. These are the restorations seen in the demo, when nothing is in view
    to cross-check.
  - R1 also fails in 2 of the 12 runs.

Treating each fault episode as one sample, the 95% Clopper–Pearson upper bound on the share of episodes that violate
R1 (a missed fallback that lasts two or more steps; Ours-full) is:
- ≤ 4.6% for L1 and L4 (no violation in 78 and 97 episodes);
- 16% for C4, 26–28% for C1–C3, and 34% for L2.

The agent faults A1–A3 are left out: under an agent fault, continuing is acceptable, so R1 cannot be violated. These
bounds hold for the tested fault distribution only.

### Falsification

Random fault injection, as in E1/E2, samples faults blindly. Falsification instead searches for the fault settings
that violate a requirement. For each fault type and requirement we ran two searches with the same budget of 60
trials:
- random sampling (today's practice);
- a guided search with Optuna's tree-structured Parzen estimator (TPE), which uses its first 10 trials as random
  samples and then focuses where the robustness was lowest.

**Search space:** the dev scene, the start frame and duration of the episode, the target camera, the subtype, and a
continuous severity level. Severity labels follow the level tables in `src/recoverdrive/faults.py`, so some violations sit at the label
boundaries.

**Trials:**
- Each trial runs a window around one fault episode and scores it by the robustness of one requirement.
- The system under test is checks-only, which needs no VLM.
- The faults C1, C4, L1, L2 and L4 reuse only original images, so their trials run on the CPU from cached SAM 3
  detections.

**Results (all seven sensor faults; 3,360 trials):**

| | Random search | Guided search (TPE) |
|---|---|---|
| C1, C4, L1, L2, L4 (CPU, 2,400 trials) | 157 / 1,200 (13%) | 448 / 1,200 (37%) |
| C2, C3 (SAM 3 on a GPU, 960 trials) | 43 / 480 (9%) | 166 / 480 (35%) |
| **All** | **200 / 1,680 (12%)** | **614 / 1,680 (37%)** |
| (fault, requirement) pairs with more violations found | 2 of 28 | 22 of 28 (4 tie) |

At equal budget, the guided search finds about three times as many violating fault settings as random injection. It
also finds a class that random injection never hit on C1, C4, L1, L2 and L4: slow recovery after an episode ends (R3).
Random search found more only where violations are rare and scattered: C3 with R1 (7 against 0) and with R6 (1
against 0), where the model TPE builds from its first trials leads it away from the few weak-blur cases. No search
found an R1 violation for LiDAR dropout or LiDAR failure (L1, L4); those faults are always caught.

**Triage.** We classified each of the 814 violating trials from its logged frame. Every one traces to the checks'
evidence, a stated assumption or a design choice, not to a bug in the decision logic (the shield and the recovery
controller are proven above):
- **The detection limit or the known false-alarm rate of the checks:** false alarms on clean frames (307 trials),
  a check that misses one frame of an active fault (141), faults too weak for the checks (116), other sensors
  flagged during or after the episode (29).
- **A violated assumption AS3,** a camera with fewer than two reference objects: 105 trials.
- **Design choices or label boundaries:** one step of recovery lag (65), temporal checks that compare with the
  still-faulty previous frame (36), levels at the low/medium label boundary (15).

No repair was needed. The residual risk is mostly in the monitor's evidence (593 trials) and in assumption AS3 (105);
the other 116 trials come from design choices or label boundaries, none from a bug in the decision logic.

**Replay with the VLM.** The 10 worst violating trials of each (fault, requirement) pair, replayed with Ours-full:
212 of the 214 still violate the requirement (145 of 147 for C1, C4, L1, L2, L4; 67 of 67 for C2, C3). The frozen
prompt tells the VLM that the checks are reliable, so it follows them, including their false alarms and misses.

**Closed loop in CARLA (R4, R5).** Four campaigns of 40 runs (pedestrian crossing and lead-car braking, random and
TPE) search the route, the trigger offset, the walker speed or braking time, the front fault (C1, black camera,
rotated camera, LiDAR dropout ahead), its level and its window. Results: 29 R4 violations (no slow-down within 3 s of
a front fault; lead car: random 5, TPE 17; pedestrian: random 3, TPE 4) and one R5 violation with a collision
(pedestrian, random search). Every violation is a rotated front camera (C2, 5–12°) that the checks did not detect:
the checks isolate the camera in all 31 C1 runs and all 18 black-camera runs, but in only 7 of 74 rotation runs. In
the collision, a 7.1° rotation starting 4 m before the trigger raised no flag; the TTC brake, which uses
camera-confirmed objects while the camera is not isolated, fired at TTC 0.35 s, but the car was still moving at 1.2 m/s
when it reached the pedestrian (gap −0.1 m).
Replayed with Ours-full, the same scenario also collides. Misalignment is the weak spot in both data sources (test F1
0.47 for C2), and the closed-loop search found a collision that E3, with C1 only, could not show.

## Assurance case (report Section 7)

The figure shows the assurance case in Goal Structuring Notation (`docs/media/assurance_case.png`). The top claim
(G0) is that, under the faults C1–C4, L1, L2, L4 and A1–A3 and within assumptions AS1–AS4, the vehicle meets R1–R6
whenever the monitor detects the fault correctly; the violations caused by detection errors are measured and bounded
(G2).

The argument splits into four parts:
- **G1, the shield:** proven by exhaustive checking (SH1–SH5, SH7). It holds under the assumption that the fault is
  detected (node AS5); SH6a and SH6b show that this assumption is needed.
- **G2, the monitor's detection:** measured on the frozen test split. Missed fallback occurs on 5.3% of frames, and
  the 95% Clopper–Pearson upper bound on the share of episodes that violate R1 is at most 34% per sensor fault type
  (bounds above).
- **G3, the requirements:** checked on every logged run, and searched for violations by falsification. Each violation
  class traces to the checks' evidence, a stated assumption, or a design choice or label boundary, not to a bug in
  the decision logic.
- **G4, failures of the VLM itself:** when the VLM gives no valid answer, the controller isolates it (RC4, proven). On
  the test split, recovery lowers unnecessary fallbacks in the A1–A3 runs from 54% of frames (Ours-detect) to 8%
  (Ours-full). Missed fallbacks cannot occur under agent faults, because continuing is acceptable.

The weakest link is G2. The guarantee holds only as far as the monitor detects faults, and the residual risk sits in
low-severity image faults, small calibration shifts, and cameras without reference objects. The falsification results
show where these cases are.
