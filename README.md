# How Much Bandwidth Does Telehealth Pose Estimation Need? Effects of H.264 Compression and Resolution on MediaPipe Joint Angles

Code and result tables for the paper of the same title. MoVi phone-camera videos are re-encoded along an H.264 bitrate ladder and a resolution ladder, and the change in MediaPipe peak knee and elbow flexion error against motion capture is measured relative to the native video. Includes a training-free flip-ensemble and visibility-weighted smoother, its ablations, and a second-estimator check.

## Contents

| Path | What it is |
|---|---|
| `src/angles.py` | Joint-angle definitions, gap filling and filtering, shared by MediaPipe and mocap data. |
| `src/figstyle.py` | Shared figure style for all four papers (IEEE: 3.5 in single column, 7.16 in double column). |
| `src/extract_mediapipe.py` | Run MediaPipe PoseLandmarker (Tasks API) on a video and save per-frame landmarks. |
| `src/run_mp_jobs.py` | Generic MediaPipe job runner for Papers 5-7 (2026-11-17). |
| `src/extract_rtmpose.py` | Second-estimator extraction (pre-registered 2026-11-17, docs/second_estimator_plan.md). |
| `src/run_rtm_jobs.py` | Job runner for the second estimator (docs/second_estimator_plan.md). Mirrors each paper's MediaPipe job list (same videos, frame rates, keep patterns and crops) and writes to results/paperN/rtmpose[_3d]/... . Usage: python src/run_rtm_jobs.py STAGE [workers]   STAGE in p1 p3 p4 p5 p6 p8 p2_3d p7_3d |
| `src/calibrate_rtm3d.py` | Reference-free depth-scale calibration for RTMW3D output (docs/second_estimator_plan.md, fixed 2026-11-17). RTMW3D gives x, y in model-input pixels and a normalised depth z (not metric). For each video one factor s rescales z (z' = s*z), chosen on a log grid (10 to 2000, 200 values) to minimise the summed coefficient of variation across frames of four limb-length ratios: thigh, shank, upper arm and forearm (left and right averaged), each divided by the frame's summed length of all eight limbs. Uses the video only, never a reference. Usage: python src/calibrate_rtm3d.py <in_dir> <out_dir>   (writes the same npz with 'world' = calibrated x, y, s*z) |
| `src/paper7/analyze_p7deg.py` | Paper 7 (formerly "P8"): video compression / resolution vs single-camera MediaPipe kinematics, MoVi CP1. |
| `src/paper7/cp1_ready.py` | Exit 0 when every round-F CP1 video numbered <= 33 (Paper 8 plan v0.2) is on disk with a matching MD5. |
| `src/paper7/degrade.py` | Paper 8: create the 10 video-quality conditions from MoVi CP1 phone videos (plan v0.1). native = original file (not re-encoded); bitrate ladder at 720p (2.0/1.0/0.5/0.25/0.125 Mbps); resolution ladder at CRF 18 (1080/720/480/360/240 lines). libx264, preset medium, yuv420p, Lanczos scaling, audio dropped, fps unchanged. Outputs: results/paper7/videos/<condition>/F_CP1_Subject_<s>.mp4 ; restartable (existing files skipped). |
| `src/paper7/make_figures.py` | Paper 7 figures (no video frames: MoVi licence). Fig. 2 dose-response of dMAE for B and P; Fig. 3 skeleton-only drawing of one frame at native, 0.125 Mbit/s and 240 lines (MediaPipe image landmarks, rescaled to native pixels). Usage: python src/paper7/make_figures.py [analysis_dir] |
| `docs/` | Pre-registered analysis plan(s) with dated amendments, written before outcomes were computed. |
| `results/` | Result tables (16 files: CSV, JSON, text summaries). Landmark files and videos are not included. |
| `data/<dataset>/` | Checksum manifests only (MD5/SHA-256 of the files we downloaded). The data are not included. |
| `models/SHA256SUMS` | SHA-256 of the MediaPipe Pose Landmarker model files used. |

Internal numbering: plans and script names still carry the working numbers used during the study (for example a script or plan titled 'Paper 6' or a runner stage `p6`). The README and the `Reproduce` steps below give the mapping used for this paper.

## Data (not included)

- **MoVi**: Borealis Dataverse, doi:10.5683/SP2/JRHDRN (Ghorbani et al., PLoS ONE 2021); licence: MoVi data licence (non-commercial research; no redistribution). Put the round-F videos (`F_PG1_Subject_*_L.avi`, `F_PG2_...`, `F_CP1_Subject_*.mp4`) in `data/movi/`, extract the Visual3D files of `F_Subjects_1_45.tar` and `F_Subjects_46_90.tar` to `data/movi/F_Subjects_1_45/` and `data/movi/F_Subjects_46_90/`, and `Camera Parameters.tar` to `data/movi/Calib/`. Round-S files (Paper 10) go to `data/movi/S/`.

Check the downloaded files against the manifests in `data/<dataset>/`. The datasets' licences do not allow redistribution of videos or derived per-frame data, so neither is included here.

MediaPipe models: download `pose_landmarker_lite.task`, `pose_landmarker_full.task` and `pose_landmarker_heavy.task` from the MediaPipe Pose Landmarker model page into `models/`, and check them against `models/SHA256SUMS` (the results were produced with these exact files).

## Reproduce

Python 3.12 (versions used are in `results/ENVIRONMENT.txt`).

```
pip install -r requirements.txt
python src/paper7/degrade.py                  # the 10 degraded video conditions (needs FFmpeg)
python src/run_mp_jobs.py p8                 # MediaPipe on native + degraded videos, original and mirrored
python src/paper7/analyze_p7deg.py           # all outcomes
python src/run_rtm_jobs.py p8 && python src/paper7/analyze_p7deg.py --rtmpose   # second estimator
python src/paper7/make_figures.py
```

Run the commands from the repository root. Each script's docstring lists its options and outputs. MediaPipe runs skip outputs that already exist, so they can be restarted.

## Notes

- All bootstrap intervals use fixed seeds, so the analysis scripts regenerate the tables exactly from the same landmark files.
- Path columns in the result tables are relative to the repository root.
- No video frames are included. Figures that show people use frames with faces blurred and are produced only from the licensed data on your own machine.
