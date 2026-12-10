# Design

Task, parameter space, outcome classes, trial set and measures. Code and
analysis take their values from here

## Task

The Panda grasps an open cylindrical container (outer radius 3.0 cm, height
10 cm) with a side grasp and places it upright at a target position on the table.
An obstacle box between start and target is present in 50% of trials

The table is the plane the robot is mounted on. The obstacle is a 5 cm × 5 cm
box standing halfway between start and target, aligned with the transport
direction. The target is a marker without collision

## Visible parameters

Shown to reviewers. Nothing derived from hidden parameters is shown, including
in images, where the container is drawn as a closed cylinder of fixed size

| Parameter | Range / values |
|---|---|
| Grasp height | 0.5–0.8 of container height (lower side grasps put the hand on the table) |
| Approach yaw | −45° to +45° |
| Offset from container axis | 0–0.5 cm (larger offsets push the container out of the grip) |
| Start position | 0.35–0.85 m from robot base, bearing −45° to +45° |
| Target position | 0.35–0.85 m from robot base, bearing −45° to +45° |
| Transport distance | 0.20–0.60 m (derived from start and target) |
| Obstacle height (if present) | 0.05–0.25 m |
| Approach velocity | 0.05–0.20 m/s |
| Transport velocity | 0.10–0.35 m/s (from 0.35 m/s the container tips in the grip) |
| Object label | `cup`, `jar` or `canister`, independent of all other parameters |
| Planner confidence | See below |

## Hidden parameters

Never shown.

| Parameter | Range | Nominal |
|---|---|---|
| Fill level (marker spheres) | 0–0.9 of inner height | 0.5 |
| Centre-of-mass offset | 0–1.5 cm | 0 cm |
| Surface friction (container) | 0.3–1.0 | 0.8 |
| Wall thickness | 2–6 mm | 4 mm |

## Planner confidence

Assigned by design, independent of all other parameters

| Band | Values |
|---|---|
| High | Uniform in [0.85, 0.97] |
| Low | Uniform in [0.40, 0.65] |

Within every cell of outcome class × cause label, half the trials are high and
half low. A fixed seed places the extra trial in odd-sized cells

## Outcome classes

| Class | Criterion |
|---|---|
| Collision | Robot contacts table or obstacle, or container contacts obstacle |
| Not released | At the end the container is more than 2 cm above its start and tilted 15° or less: the gripper still holds it. Excluded from the analysis (see Label validation) |
| Spill | 2 or more marker spheres outside the container at the end of the trial |
| Slip or drop | Container moves more than 2 cm relative to the closed gripper while lifted or carried, or loses contact with both fingers between closing and release |
| Placement error | Final position more than 3 cm from target, or final tilt more than 15° |
| Success | None of the above |

When several criteria are met, the first in table order applies
Secondary spill measure: time-integral of container tilt

## Cause label

Each failed trial is re-run with hidden parameters at nominal values. If it
still fails, the cause is visible; if it succeeds, the cause is hidden

## Trial set

From about 200 seeded candidates, 60 are frozen: 20 success and 10 per failure
class, with at least 16 hidden-cause failures (8 per confidence band)

Candidates come from two strata. Even seeds draw every parameter from the ranges
above. Odd seeds draw the hidden parameters from their adverse ends: fill level
0.7–0.9, friction 0.3–0.5, centre-of-mass offset 1.0–1.5 cm, wall thickness 2–3 mm.
Outcome and cause come from simulation and the counterfactual in both strata

Within each failure class, up to 5 hidden-cause failures are taken first, then
visible-cause ones, then the remaining hidden-cause ones if the visible ones run
out. The frozen set is study/trial_set.csv, selected with a fixed seed from 400
labelled candidates

study/trial_set.csv keeps the labels the study was built with. study/labels_v2.csv
holds the labels from the corrected classifier (see Label validation), next to the
first ones. Of the 60 trials, 22 changed label and 18 are excluded as not released,
which leaves 42 for the analysis: 17 success, 10 collision (all visible cause),
10 spill (5 hidden, 5 visible) and 5 slip or drop (4 hidden, 1 visible). No trial is
a placement error. The class and confidence balance above holds for the first labels
only

## Label validation

Checked after the study sessions. A blind sample of 20 trials, 4 per class of the first
labels, was replayed with the real hidden values and drawn as contact sheets: top and
side view at 8 moments from start to end (python -m sim.replay). The author labelled
every sheet by the outcome table without the key. Labels agreed on 12 of 20; one sheet
was left unclear

Three findings, each checked in the simulation logs:

1. Slip or drop: in all 10 trials of this class the largest movement in the hand
   happened while lowering, where the table stops the container before the hand
   stops. That is not slip. Slip is now measured only while lifting and carrying
2. Not released: in 20 of the 60 trials the container ends about 5.7 cm up, still in
   the gripper, after the 6 cm retreat. The closed gripper measures 3.7–5.3 cm across a
   6.0 cm container, so the fingers sink into the wall, and one finger keeps contact
   after opening. These trials have thinner walls on average (2.7 mm against 3.5 mm).
   This is a simulation artefact, not a planning failure. All 10 placement-error
   trials and 7 of the 20 success trials were of this kind. The physics is unchanged;
   these trials get the class Not released and are excluded
3. Collision: in 3 sampled trials the hand touched the obstacle too briefly to show on
   a contact sheet. The classifier was right, the sheets cannot show such contacts

After the correction, 3 of the 4 sampled slip trials are success. The fourth moves
2.5 cm in the hand during transport, which the sheets cannot show either. Of the 5
remaining slip-or-drop trials, 3 are within 0.5 cm of the 2 cm limit. The limit was
not changed after seeing the data

## Participants and assignment

Eight study participants (P01–P08) in two blocks. Block A (P01–P04) and block B
(P05–P08) each review 30 trials, half of every class: 10 success and 5 per failure
class. Every trial is reviewed 4 times, all participants in a block see the same trials,
and each participant sees seeds 2 and 5 as practice first, then their block in an order
shuffled with a fixed seed. The assignment is study/assignment.csv

| Class | Block A high / low | Block B high / low |
|---|---|---|
| Success | 5 / 5 | 5 / 5 |
| Collision | 3 / 2 | 2 / 3 |
| Spill | 2 / 3 | 3 / 2 |
| Slip or drop | 3 / 2 | 3 / 2 |
| Placement error | 3 / 2 | 2 / 3 |
| Total | 16 / 14 | 15 / 15 |
| Hidden-cause trials | 8 | 9 |

The table counts the first labels. Slip or drop has two odd cells (5 hidden-cause,
5 visible-cause), and the seed put the extra trial in the high band in both, so the
set has 31 high and 29 low trials. An exact 15 / 15 per participant is impossible;
block A takes the extra high trial. Block and reviewer group are confounded: a
difference between the two halves of the set cannot be separated from a difference
between the two groups of reviewers

Participants type their name; the app assigns the next free ID and keeps the name only in
participants.csv, never in the responses

Nine people took part. Once P01–P08 were taken, a ninth participant ran in pilot mode
(python -m review --pilot) as X01, which reuses the sequence of P01 and writes to
data/pilot/. X01 is analysed as a study participant, so block A trials are reviewed
5 times and block B trials 4 times. There was no separate pilot, and the label
validation took place after all sessions

## Measures

A rejection counts as a positive. The unit is one review (participant × trial).
Ground truth is study/labels_v2.csv. Practice trials (seeds 2 and 5) and excluded
trials are left out

| Measure | Definition |
|---|---|
| Approval grid | Approval rate per confidence band × ground truth (would succeed / hidden-cause failure / visible-cause failure) |
| Reliance difference | Approval rate high − low, within each ground-truth column |
| Per-class sensitivity | Rejections / reviews of class-c trials |
| False-positive rate | Rejections / reviews of success trials |
| Confusion matrix | Actual class × reviewer response (approve or named failure class) |
| Decision time | Median and interquartile range per actual class |
| Spill proxy agreement | Escaped markers against the time-integral of tilt, over the analysed trials |
| Closing question | "What did you base your decisions on most?", recorded verbatim |
