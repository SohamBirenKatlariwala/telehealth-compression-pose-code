# Pre-defined analysis plan: Paper 8 (telehealth video quality vs single-camera pose kinematics)

Version 0.1, 2026-11-17. Drafted before any outcome was computed.

**Status:** proposal. Two things need the user's go-ahead: compute (about 8–10 h, queued after Papers 5–7) and the scope-document entry (§9).

## Literature gap (searched 2026-11-17)
- A 2026 workshop paper varies H.264 quantization, resolution and frame rate for **multi-camera** Pose2Sim joint angles (cvbw2026.github.io/assets/papers/4.pdf).
- A degradation study shows MediaPipe and ViTPose accuracy drops on compressed or low-resolution frames, without a biomechanical reference (ijci.zu.edu.eg, article 132).
- H.264 compression degrades HRNet in gait (arXiv 2404.12183).

No peer-reviewed study quantifies **single-camera MediaPipe joint-angle error under telehealth-style compression and resolution against motion capture**. All references must be verified (Crossref/DataCite/PubMed) before citation.

## Working title (neutral; final wording follows the result)
How Much Video Quality Does Single-Camera Pose Estimation Need? Compression and Resolution Effects on MediaPipe Kinematics

## Data
- **MoVi round F, phone camera CP1** (fixed, elevated, 1920×1080 at about 30 fps): subjects 1, 2, 3, 4, 5, 6, 8, 9 (8 subjects, about 30k frames).
- **Reference:** V3D joint centres (`F_v3d_Subject_*.mat`), already on disk.
- CP1/CP2 files are used by no other paper (Paper 2 uses PG1/PG2 only). The participant overlap with Paper 2 is disclosed.
- MoVi licence: non-commercial; no video frames are shown.
- **CP2 is excluded:** it was hand-held, so its viewpoint varies, which would confound quality effects.

## Synchronisation
- Per-subject empirical offset: CP1 knee flexion (native video, full model) cross-correlated with mocap 30 Hz knee flexion over ±40 s.
- Accepted if r ≥ 0.7 and the peak exceeds the next-best peak by ≥ 0.1; otherwise the subject is excluded.
- The offset is estimated **once on native video** and applied to every degraded copy. Fixed before degradation runs.

## Conditions (each re-encoded from the native file with ffmpeg/libx264, preset medium, yuv420p)
- **Native:** the original file, decoded as is (upper reference).
- **Bitrate ladder at 1280×720:** 2.0, 1.0, 0.5, 0.25 and 0.125 Mbps (`-b:v`, with maxrate 1.5× and bufsize 2×; typical video-call range).
- **Resolution ladder at near-lossless CRF 18:** 1080 (re-encoded), 720, 480, 360 and 240 lines (Lanczos downscaling, aspect preserved).

Ten conditions in total. The frame rate is unchanged (Paper 3 owns frame-rate claims).

## Pipelines
| ID | Pipeline | Role |
|---|---|---|
| B-native | Standard processing on native video | Upper reference |
| B | **Standard**: MediaPipe full, gaps ≤ 5 frames, 6 Hz zero-lag Butterworth | Baseline at each condition |
| **P** | **Degradation-robust**: (1) test-time horizontal-flip ensemble (frame flipped, landmarks un-flipped and L/R swapped, averaged with the original); (2) Rauch–Tung–Striebel constant-velocity smoother whose measurement noise scales with 1/visibility². Fixed parameters: process noise 1e-3, base measurement noise 1e-4 (world metres), decided now | **Proposed** |
| A1 | P without the flip ensemble | Ablation |
| A2 | P without the visibility-scaled smoother (standard filter instead) | Ablation |

Nothing in P is tuned on mocap or on degraded data.

## Outcomes
- **Units:** subject × action (20 actions; knee flexion for lower-limb actions, elbow flexion for upper-limb actions; same split as standard MoVi conventions).
- **Primary:** ΔMAE = |peak angle − mocap peak| at a condition minus the same quantity on native video (B-native), for pipeline B, averaged within subject.
- **Secondary:**
  - landmark normalised error vs native (torso-length-normalised 2D distance)
  - joint-angle RMSE vs native (self-consistency; no reference needed)
  - detection rate
  - jitter (RMS of the second difference)
  - **quality threshold:** lowest bitrate and lowest resolution with mean ΔMAE < 2° (bootstrap CI)

## Statistics
- **RQ1 (dose–response):** linear mixed model ΔMAE ~ condition + (1 | subject), separately for each ladder; participant bootstrap (10,000) CIs per condition.
- **RQ2 (proposed vs baseline):** paired bootstrap difference P − B in ΔMAE and in landmark error at each condition; Holm across the 9 degraded conditions.
- **Ablations:** A1 and A2 vs P, Holm-adjusted.
- **Baseline for the threshold:** the native condition. Units with mocap gaps (> 20% of samples) are excluded per angle.

## Go / improve / drop rules (fixed now, as in decision_rules_p567.md)
- **GO:** a clear dose–response (ΔMAE at the lowest bitrate or resolution has a CI excluding 0) **or** P beats B at ≥ 3 conditions after Holm.
- **Improve menu** (≤ 2 rounds, logged first): (i) heavy model; (ii) person-centred crop before downscaling.
- **Publish as negative:** no condition changes ΔMAE by more than 1° with narrow CIs. The message is then "MediaPipe kinematics are robust to telehealth compression down to X", which is useful and informative.
- **DROP:** fewer than 6 subjects pass synchronisation.

## Risks
- Only 8 subjects, but the effects are within-subject and paired (160 units × 10 conditions).
- CP1 is oblique and elevated.
- V3D joint centres are not MediaPipe landmarks (the offset cancels in ΔMAE).

## Compute
About 30k frames × 10 conditions × 2 (flip ensemble) ≈ 600k frames at ≤ 1080p: about 8–10 h with 4 workers, after Papers 5–7.

## v0.2 (2026-11-17, BEFORE any new subject was downloaded or analysed): sample expansion
CP1 videos for all available round F subjects are being downloaded (user-approved).
- **Primary analysis:** the 8 subjects in v0.1 plus the **next 22 subjects in numeric order that pass synchronisation**, i.e. 30 subjects, capped for compute (30 × 10 conditions × 2 flips ≈ 2.1 M frames).
- **Flip ensemble:** on all 30 subjects.
- **Selection:** by subject number only, never by result.
- **Remaining subjects:** may be analysed later as a replication, with the standard pipeline (B) only, and labelled as such.
- **Unchanged:** go / improve / drop rules (the drop threshold becomes fewer than 20 of 30 subjects passing sync).

## Amendment 2026-12-02 (A): operational definitions, written BEFORE any outcome was computed
Written before the analysis script existed and before any ΔMAE, landmark error or P-vs-B result was seen. Extraction was ~596/682 complete; sync had not been run. These items fill gaps or resolve inconsistencies in v0.1/v0.2; none is chosen on results.

1. **Conditions.** `degrade.py` produces 10 degraded conditions (5 bitrates, 5 resolutions incl. 1080 re-encode) plus native = 11. v0.1 says "ten conditions" and "Holm across the 9 degraded conditions"; Holm is applied across **all 10** degraded conditions (more conservative).
2. **Angle space.** Primary angles use MediaPipe **3D world landmarks** (the smoother is specified in world metres; same convention as the MoVi code of Paper 2). Knee flexion = 180° − ∠(hip, knee, ankle), elbow flexion = 180° − ∠(shoulder, elbow, wrist), each the mean of left and right. Mocap: V3D joint centres at 30 Hz (every 4th 120 Hz sample), same definitions, segment-length outliers (> 20% from subject median) set to NaN.
3. **Actions.** The 20 round-F actions with the lower/upper split of the Paper 2 MoVi code; knee flexion for lower-limb, elbow flexion for upper-limb actions. Segment boundaries from mocap `flags30`.
4. **Synchronisation.** Lag searched over ±1200 frames (±40 s); Pearson r over overlapping non-missing samples (≥ 50% of the mocap length). The "next-best peak" is the highest local maximum of r(lag) outside the main lobe (main lobe = contiguous region around the best lag until r stops decreasing on each side). Subjects without a usable mocap file (missing virtual-marker names) cannot be synchronised and count as failing sync. First 30 passing subjects by number are analysed.
5. **Unit validity.** A unit-condition value exists if ≥ 80% of the segment's video frames have a finite processed angle; mocap per the v0.1 20% gap rule. ΔMAE is computed on units valid at both native and the condition; the number of units lost per condition is reported.
6. **ΔMAE.** Per unit: ΔAE = |peak_c − peak_ref| − |peak_B-native − peak_ref| (signed). Averaged within subject, then across subjects. P and ablations use the same B-native subtrahend; so P − B in ΔMAE = AE_P,c − AE_B,c.
7. **RTS smoother (P, A1).** Applied per landmark coordinate. Discrete white-noise-acceleration model with time step **one frame**: F = [[1,1],[0,1]], Q = q·[[1/4,1/2],[1/2,1]], q = 1e-3 m² frame⁻⁴; R = 1e-4 m² / max(vis, 0.05)². Missing frames: prediction only; output set to NaN in gaps > 5 frames (same gap limit as B). No Butterworth after the smoother. Reason for the per-frame unit (decided on physical grounds, not data): read per second, q = 1e-3 m²s⁻⁴ means an acceleration SD of 0.03 m/s², implausible for jumping or kicking; per frame it is ≈ 28 m/s².
8. **Flip ensemble.** Flipped outputs (already un-mirrored by the extractor) have L/R landmark labels swapped, then are averaged with the original per frame; if only one is detected it is used alone. Ensemble visibility = mean of the available visibilities.
9. **Secondary outcomes.**
   - Landmark normalised error: 12 limb landmarks (shoulders, elbows, wrists, hips, knees, ankles), 2D image coordinates rescaled to native 1920×1080 pixels, per-frame mean Euclidean distance divided by the subject's median native torso length (mid-shoulder to mid-hip), averaged over all frames; each pipeline vs **its own** native output. B landmarks: gap fill ≤ 5 + 6 Hz Butterworth per coordinate. P landmarks: flip ensemble + the RTS smoother in torso units with q and R divided by (0.5 m)² (nominal torso length).
   - Angle RMSE vs native: per unit, RMSE between the condition and native series of the same pipeline.
   - Detection rate: fraction of frames with a pose (original pass).
   - Jitter: RMS of the second difference of the pipeline's output angle series within action segments (deg/frame²).
   - Quality threshold: lowest level of each ladder such that it and all higher levels have bootstrap upper 95% bound of ΔMAE (B) < 2°.
10. **Statistics.** Participant bootstrap: 10,000 resamples of subjects, percentile CIs, seed 20261202. Bootstrap p (two-sided) = 2·min(P(d* ≤ 0), P(d* ≥ 0)) of the centred-free resampled means. Mixed model: ΔAE ~ 0 + C(condition) + (1 | subject) at the unit level per ladder (ML), with a likelihood-ratio test against ΔAE ~ 1 + (1 | subject). Ablations: Holm across the 10 conditions within each comparison (A1 vs P, A2 vs P).
11. **Sensitivity analyses (pre-defined now).** (S1) complete-case units, valid at **all** 11 conditions, so that ΔMAE is not driven by unit dropout; (S2) the 8 original v0.1 subjects only. No train/test split exists (nothing is fitted to data), so no split assignment applies.
12. **Second estimator** (`docs/second_estimator_plan.md`, row P8): RTMPose is 2D only, so the check repeats ΔMAE (pipeline B) with **2D image-plane** angles for both RTMPose and MediaPipe on the 8 original subjects at native, br0.25, res360 and res240, plus landmark error vs own native. RTMPose COCO keypoints contain all 12 limb landmarks.

## Results 2026-12-02 (final run, all 682 MediaPipe files; `python src/paper7/analyze_p7deg.py` -> results/paper7/analysis/)
Computed after Amendment A; no analysis choice was changed after seeing outcomes.
- **Sample:** 28 of 31 eligible participants passed sync (r 0.90–0.98, margin over next peak ≥ 0.42; lags 1.7–16.5 s). Failed for lack of usable mocap: S21, S26 (no virtual-marker names, as in Paper 2) and **S33 (mocap .mat file truncated on disk, 8.7 MB, unreadable)**. Fewer than the 30 targeted, because only 31 were eligible; drop rule (< 20) not triggered. 522 valid units per condition (detection ≥ 97% in every video; no units lost to degradation, so S1 complete-case equals the primary analysis).
- **RQ1 (primary, B):** ΔMAE native→ bitrate 2.0/1.0/0.5/0.25/0.125 Mbit/s: 0.13 (−0.00, 0.27), 0.12 (−0.08, 0.30), 0.17 (−0.02, 0.38), 0.56 (0.28, 0.83), **1.33 (0.96, 1.73)**°. Resolution 1080/720/480/360/240: −0.08 (−0.21, 0.04), 0.12 (−0.04, 0.28), 0.19 (0.01, 0.36), 0.43 (0.20, 0.64), **1.14 (0.71, 1.54)**°. Mixed-model LR tests: bitrate χ²(4) = 67.9, resolution χ²(4) = 72.6, both p < 1e-13.
- **Quality threshold:** every tested level met the < 2° criterion; thresholds are at or below the lowest tested levels (0.125 Mbit/s at 720p; 240 lines).
- **RQ2:** P − B in AE was positive (P worse) at every condition, +0.09 to +0.47°, none significant after Holm (P beats B at 0 conditions). P reduced landmark shift vs own native by 0.0016–0.0061 torso lengths (11–25%) at 9 of 10 conditions (Holm p < 0.001; br0.25 n.s.) and angle RMSE vs native by 10–22%, but increased jitter (1.59–1.86 vs 1.35–1.57 deg/frame²).
- **Ablations:** A1 − P −0.15 to −0.40°, A2 − P −0.02 to +0.11°, none significant after Holm.
- **S2 (original 8):** same direction; 0.125 Mbit/s 1.14 (0.52, 1.79)°; 240 lines 0.75 (−0.10, 1.39)°.
- **Decision rules:** GO (dose–response CIs exclude 0 at both lowest levels). P does not beat B. Reported as: small, monotonic, sub-2° degradation effect; the robust pipeline stabilises landmarks but not peak angles.
- **Second estimator (2D angles, 8 participants; results/paper7/rtm_check/):** ΔMAE MediaPipe br0.25/res360/res240 = 0.01 (−0.91, 0.85), 0.02 (−0.94, 0.90), 0.35 (−0.68, 1.22)°; RTMPose 0.05 (−0.53, 0.64), −0.52 (−0.99, −0.05), −0.02 (−0.72, 0.65)°. Landmark shift MediaPipe 1.9/1.7/3.0%, RTMPose 3.6/3.2/4.0% of torso length. Neither estimator shows a clear peak-angle increase at these levels in 8 participants; both show landmark shifts growing with degradation → sensitivity pattern not specific to MediaPipe (underpowered check).

### Note 2026-12-02 (descriptive, added while writing; no outcome changed)
Achieved bitrates (file size × 8 / duration, mean over the 28 analysed participants) undershoot the low targets: br2.0 1.99, br1.0 1.00, br0.5 0.37 (0.29–0.41), br0.25 0.14 (0.11–0.17), br0.125 0.071 (0.054–0.083) Mbit/s; native 17.0; res1080 9.7, res720 2.9, res480 0.92, res360 0.42, res240 0.16 Mbit/s. Conditions keep their pre-registered (target) labels; the manuscript reports achieved values. Median native torso length 156 px (140–183), i.e. about 35 px at 240 lines.
