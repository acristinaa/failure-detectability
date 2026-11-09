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
| Spill | 2 or more marker spheres outside the container at the end of the trial |
| Slip or drop | Container moves more than 2 cm relative to the closed gripper, or loses contact with both fingers before release |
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

## Measures

A rejection counts as a positive. The unit is one review (participant × trial)

| Measure | Definition |
|---|---|
| Approval grid | Approval rate per confidence band × ground truth (would succeed / hidden-cause failure / visible-cause failure) |
| Reliance difference | Approval rate high − low, within each ground-truth column |
| Per-class sensitivity | Rejections / reviews of class-c trials |
| False-positive rate | Rejections / reviews of success trials |
| Confusion matrix | Actual class × reviewer response (approve or named failure class) |
| Decision time | Median and interquartile range per actual class |
| Closing question | "What did you base your decisions on most?", recorded verbatim |

