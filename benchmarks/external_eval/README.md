# External benchmark preparation

This implements the requested GolfDB six-event system comparison and prepares a
GolfSwing/GolfPose 2D spatial and club tracking comparison, following section 5 of
`results/paper figures and tables guide.md`. No model accuracy results are claimed.

## Data and scope

- GolfDB official `golfDB.mat`: 1,400 swings, 8,400 selected event labels. Videos
  are the official 160 x 160 GT-cropped archive. All methods receive these same
  assisted crops; this is a low-resolution external profile, not original 720p or
  a test of automatic full-image person localization. Upscaling does not recover detail.
- Events: Address/P1, Toe-up/P2, Mid-backswing/P3, Top/P4,
  Mid-downswing/P5, Impact/P7. Current P1 boundary and body-only proxies stay
  unchanged; their errors are part of this comparison. This is a six-event subset,
  not the official eight-event leaderboard and not full P1-P10 validation.
- GolfSwing is the dataset used by the GolfPose project, not a second independent
  dataset. Author authorization is required: mhlee.cs09@nycu.edu.tw, linked from
  https://github.com/MingHanLee/GolfPose. No email has been sent.
- Need RGB sequences (or deterministically assembled images), 2D/3D GT,
  camera calibration, frame synchronization, and subject metadata. Preserve G5/G6
  only after confirming **all** loaded checkpoint training subjects; do not assume
  the example split proves no overlap for every checkpoint.
- Six-event sequences demonstrate correctness across the six evaluated events.
  Full ten-stage validation requires separate, independently annotated P1-P10 data.

## Download and build canonical tables

From the project root, use a workspace-local temporary directory:

```powershell
$env:TEMP = "$PWD\.tmp"
$env:TMP = "$PWD\.tmp"
.\.venv\Scripts\python.exe -m benchmarks.external_eval.download --videos --extract
.\.venv\Scripts\python.exe -m benchmarks.external_eval.prepare golfdb --timestamps
```

Downloads have SHA256 and per-resource statuses in
`datasets/external/download_status.json`. Existing downloads are reused.
`prepare` reads the original MATLAB annotations without pandas/pickle. Official
source boundaries are inclusive; clip labels are `event - clip_start` (zero-based).
Every decoded clip must have `clip_end - clip_start + 1` frames. Canonical timestamps
are ffprobe presentation timestamps, or OpenCV's FFmpeg decoder POS_MSEC when
ffprobe is unavailable; provider is saved per frame. Invalid/duplicate timestamps
fail preparation; nominal FPS is never silently substituted. Time errors are
media/playback time, not real movement time for unknown slow-motion ratios.

Generated `data/golfdb/` contains the full manifest, six-event GT, source groups,
official split, source hash, availability inventory, protocol, and per-frame timestamps.
Original individual annotations, adjudication, and impact visibility are unavailable;
they are explicitly recorded as unknown, not invented as visible or dual-reviewed.
Review `development_exposure` and reserve whole source groups before tuning.
For a pilot, predeclare IDs and mark their source groups development thereafter.

## Plan and run (four event workflows)

```powershell
.\.venv\Scripts\python.exe -m benchmarks.external_eval.run --manifest benchmarks/external_eval/data/golfdb/manifest.csv --ids golfdb_0 --out runs/external_eval/pilot_plan_v1
# NEW output directory for actual execution:
.\.venv\Scripts\python.exe -m benchmarks.external_eval.run --manifest benchmarks/external_eval/data/golfdb/manifest.csv --ids golfdb_0 --out runs/external_eval/pilot_v1 --execute
.\.venv\Scripts\python.exe -m benchmarks.external_eval.evaluate events --data benchmarks/external_eval/data/golfdb --runs runs/external_eval/pilot_v1/runs.csv --out runs/external_eval/pilot_v1/tables
```

No IDs means the entire frozen manifest, not a success-selected subset. Runs are
serialized. Every planned task is written before inference, and retains CLI command,
exit code, timeout/failure status, logs and elapsed E2E time; one failure does not
abort later attempts. New output directories prevent historical result overwrites.
Source snapshots include untracked Python implementations, tracked/staged diffs,
dependency versions and checkpoint hashes. Actual devices are `unverified` until
checked from model logs: do not use the default profile as a controlled speed claim.
Default timeout is 3,600 seconds per task; rendering is included in E2E.

## Event acceptance and outputs

- `T2_events.csv`: per-swing macro and event micro PCE, coverage, conditional
  median/P90 frame error, complete six-event correct **and ordered** sequence rate,
  program completion rate. Fixed @1/@2 and sample-dependent GolfDB tolerance are
  separate protocol rows. Also report with/without P7; the complete six-event
  sequence rate is NA for the five-event variant.
- `T3_events.csv`: per-event sample counts, PCE@2 and coverage.
- `event_predictions.csv`, `event_metrics.csv`, `failure_cases.csv`: retain missing
  predictions, partial artifacts, time provenance, GT status and failure evidence.
- Missing/invalid/out-of-range predictions count as errors in PCE. Conditional
  localization error is accompanied by coverage; zero denominator is NA.
- Paired delta against predeclared YOLO baseline and source-group bootstrap 95% CI
  are computed only for primary fixed @2 with all six events. Fewer than two groups:
  no CI. Seed 20261127, 2,000 resamples; repeated runs are not independent swings.
  Small-group CIs are descriptive; inspect per-swing rows, do not overstate certainty.
- Impact temporal correctness never establishes a captured contact pose or downstream
  assessment eligibility. No confidence-as-accuracy or pose-similarity-as-GT scoring.

## GolfSwing import and three-workflow spatial comparison

After authorized data arrives, copy `golfswing_mapping.template.json`, fill verified
joint indices by **name**, and list sequences. Each sequence requires `swing_id`,
`subject`, `action`, `camera_index`, `video`, `gt_start_frame`, `complete_swing`,
`view`, `development_exposure`. A swing ID identifies the camera-specific input;
all cameras of the same acquisition share their original source and subject group.
Set review flags only after auditing data semantics and training overlap.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.external_eval.prepare golfswing --annotations datasets/external/golfswing/data_2d_golf_gt.npz --mapping benchmarks/external_eval/golfswing_mapping.verified.json --out benchmarks/external_eval/data/golfswing
.\.venv\Scripts\python.exe -m benchmarks.external_eval.run --manifest benchmarks/external_eval/data/golfswing/manifest.csv --workflows yolo golfpose rtmw --out runs/external_eval/golfswing_v1 --execute
.\.venv\Scripts\python.exe -m benchmarks.external_eval.evaluate spatial --data benchmarks/external_eval/data/golfswing --runs runs/external_eval/golfswing_v1/runs.csv --out runs/external_eval/golfswing_v1/tables
```

Current spatial output is **exported tracked/cleaned 2D**, not raw detector output:
body 12 common joints (foot denotes the verified ankle mapping), GT torso-normalized
PCK@0.10 (missing predictions count wrong), pixel error, shaft-axis angular error,
axis-within-10-degree rate including missing predictions, coverage and longest run
of missing evaluated samples. Reference torso requires finite bilateral shoulder
and hip points. Missing-scale exclusions are counted.

RTMW shaft/hosel columns contain box centres. Their distances to mocap markers are
diagnostic only, excluded from exact-marker PCK. Common undirected axis evaluation
is marked as proxy direction for RTMW; no claim of precise clubhead/hosel recovery.
Use GT visibility annotations if supplied: projected mocap points alone do not
establish visual visibility. Identity switches/wrong-target rates need independent
target labels and are not inferred from detection counts. This implementation does
not yet evaluate calibrated 3D MPJPE/PA-MPJPE or raw-detector stages; those require
authorized camera/unit/marker contracts and separate adapters, not guessed indices.

## Verification

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_external_eval -v
```

Acceptance cases cover complete CLI failures in PCE denominators, canonical time
mapping, interval labels, unobservable exclusions, out-of-range predictions,
paired source groups, and exact-marker versus box-centre semantics. Real GolfSwing
import remains unverified until the author-authorized files arrive.
