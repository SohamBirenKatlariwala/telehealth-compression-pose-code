"""Paper 7 (formerly "P8"): video compression / resolution vs single-camera MediaPipe kinematics, MoVi CP1.

Implements docs/analysis_plan_paper7.md v0.1 + v0.2 + amendment 2026-12-02 (A) exactly:
  conditions : native + br{2.0,1.0,0.5,0.25,0.125} (720p) + res{1080,720,480,360,240} (CRF 18)
  pipelines  : B (standard: gaps<=5, 6 Hz Butterworth), P (flip ensemble + visibility-scaled RTS smoother),
               A1 (P without flip), A2 (P without smoother = flip ensemble + standard filter)
  primary    : dMAE = |peak_c - peak_ref| - |peak_Bnative - peak_ref| (3D world angles; knee for lower-limb
               actions, elbow for upper-limb actions), averaged within subject, participant bootstrap
Usage:
  python src/paper7/analyze_p7deg.py            final run (requires all 682 MediaPipe files)
  python src/paper7/analyze_p7deg.py --test     development run on whatever files exist (separate output folder)
  python src/paper7/analyze_p7deg.py --rtmpose  second-estimator check (2D angles, 8 subjects, 4 conditions)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from angles import angle_at, fill_gaps, lowpass  # noqa: E402

TEST = "--test" in sys.argv
RTM = "--rtmpose" in sys.argv
MPDIR = ROOT / "results" / "paper7" / "mediapipe"
RTMDIR = ROOT / "results" / "paper7" / "rtmpose"
OUT = ROOT / "results" / "paper7" / ("rtm_check" if RTM else ("analysis_test" if TEST else "analysis"))
OUT.mkdir(parents=True, exist_ok=True)
MOCAP_DIRS = [ROOT / "data/movi/F_Subjects_1_45", ROOT / "data/movi/F_Subjects_46_90"]

BR = ["br2.0", "br1.0", "br0.5", "br0.25", "br0.125"]
RES = ["res1080", "res720", "res480", "res360", "res240"]
DEG = BR + RES
CONDS = ["native"] + DEG
LADDER = {**{c: "bitrate" for c in BR}, **{c: "resolution" for c in RES}}
ORIG8 = [1, 2, 3, 4, 5, 6, 8, 9]
CAND = [s for s in range(1, 34)]                         # plan v0.2: subjects <= 33, first 30 passing sync
if RTM:
    CAND, CONDS, DEG = ORIG8, ["native", "br0.25", "res360", "res240"], ["br0.25", "res360", "res240"]
NBOOT, SEED = 10_000, 20261202
FS, MAXGAP = 30.0, 5

LOWER = ["sitting_down", "cross_legged_sitting", "vertical_jumping", "jumping_jack", "kicking", "walking", "jogging",
         "running_in_spot", "sideways", "crawling"]
UPPER = ["hand_waving", "pointing", "throw/catch", "stretching", "scratching_head", "checking_watch", "phone_talking",
         "taking_photo", "crossarms", "hand_clapping"]
# MediaPipe indices of the 12 limb landmarks and their left/right partners (for the flip label swap)
LIMB = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
SWAP = np.arange(33)
for a, b in [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
             (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]:
    SWAP[a], SWAP[b] = b, a
MPI = {"L": dict(sh=11, el=13, wr=15, hip=23, kn=25, an=27), "R": dict(sh=12, el=14, wr=16, hip=24, kn=26, an=28)}

# RTS smoother (amendment A item 7): DWNA model, time step one frame
Q_ACC, R_BASE, VIS_MIN = 1e-3, 1e-4, 0.05
TORSO_NOMINAL = 0.5                                     # m; image-landmark smoother runs in torso units


# ----------------------------------------------------------------------------------------------- signal helpers
def prep(x):
    return lowpass(fill_gaps(x, MAXGAP), fs=FS, fc=6.0)


def gap_mask(valid, maxgap=MAXGAP):
    """True where a frame lies in a run of missing frames longer than maxgap, or before/after all data."""
    bad = np.zeros(len(valid), bool)
    n, i = len(valid), 0
    while i < n:
        if not valid[i]:
            j = i
            while j < n and not valid[j]:
                j += 1
            if i == 0 or j == n or (j - i) > maxgap:
                bad[i:j] = True
            i = j
        else:
            i += 1
    return bad


@njit(cache=True)
def _rts_core(z, R, obs, q):
    T, K = z.shape
    out = np.empty((T, K))
    xp = np.empty((T, 2)); xf = np.empty((T, 2)); Pp = np.empty((T, 3)); Pf = np.empty((T, 3))
    for k in range(K):
        x0 = 0.0
        for t in range(T):
            if obs[t, k]:
                x0 = z[t, k]; break
        x = np.array([x0, 0.0]); P = np.array([1.0, 0.0, 1.0])
        for t in range(T):
            if t > 0:                                   # predict, F = [[1,1],[0,1]], Q = q[[1/4,1/2],[1/2,1]]
                x = np.array([x[0] + x[1], x[1]])
                P = np.array([P[0] + 2 * P[1] + P[2] + 0.25 * q, P[1] + P[2] + 0.5 * q, P[2] + q])
            xp[t] = x; Pp[t] = P
            if obs[t, k]:                               # update, H = [1, 0]
                S = P[0] + R[t, k]
                k0 = P[0] / S; k1 = P[1] / S; y = z[t, k] - x[0]
                x = np.array([x[0] + k0 * y, x[1] + k1 * y])
                P = np.array([(1 - k0) * P[0], (1 - k0) * P[1], P[2] - k1 * P[1]])
            xf[t] = x; Pf[t] = P
        s0 = xf[T - 1, 0]; s1 = xf[T - 1, 1]; out[T - 1, k] = s0
        for t in range(T - 2, -1, -1):                  # RTS backward pass, C = Pf F^T Pp^-1
            a00, a01, a11 = Pf[t, 0], Pf[t, 1], Pf[t, 2]
            b00, b01, b11 = Pp[t + 1, 0], Pp[t + 1, 1], Pp[t + 1, 2]
            det = b00 * b11 - b01 * b01
            i00, i01, i11 = b11 / det, -b01 / det, b00 / det
            m00, m01, m10, m11 = a00 + a01, a01, a01 + a11, a11
            d0 = s0 - xp[t + 1, 0]; d1 = s1 - xp[t + 1, 1]
            n0 = xf[t, 0] + (m00 * i00 + m01 * i01) * d0 + (m00 * i01 + m01 * i11) * d1
            n1 = xf[t, 1] + (m10 * i00 + m11 * i01) * d0 + (m10 * i01 + m11 * i11) * d1
            s0, s1 = n0, n1; out[t, k] = s0
    return out


def rts(z, vis, q=Q_ACC, r0=R_BASE):
    """Constant-velocity RTS smoother per column. z: (T, K) measurements (NaN = missing), vis: (T, K)."""
    obs = np.isfinite(z) & np.isfinite(vis)
    R = r0 / np.maximum(np.where(np.isfinite(vis), vis, VIS_MIN), VIS_MIN) ** 2
    out = _rts_core(np.where(obs, z, 0.0), R, obs, float(q))
    for k in range(z.shape[1]):
        out[gap_mask(obs[:, k]), k] = np.nan
    return out


# ----------------------------------------------------------------------------------------------------- loading
def mocap(s):
    mat = next((d / f"F_v3d_Subject_{s}.mat" for d in MOCAP_DIRS if (d / f"F_v3d_Subject_{s}.mat").exists()), None)
    if mat is None:
        raise FileNotFoundError(s)
    mv = sio.loadmat(mat, squeeze_me=True, struct_as_record=False)[f"Subject_{s}_F"].move
    V = mv.virtualMarkerLocation.astype(float)
    V[(V == 0).all(-1)] = np.nan
    V[np.abs(V) > 1e8] = np.nan
    names = list(mv.markerName[67:])
    key = {"hip": "HIP", "kn": "KJC", "an": "AJC", "sh": "SJC", "el": "EJC", "wr": "WJC"}
    V30 = V[::4]
    J = {(sd, k): V30[:, names.index(f"{sd}{v}")].copy() for sd in "LR" for k, v in key.items()}
    for sd in "LR":
        for a, b in [("hip", "kn"), ("kn", "an"), ("sh", "el"), ("el", "wr")]:
            L = np.linalg.norm(J[(sd, a)] - J[(sd, b)], axis=1)
            bad = np.abs(L - np.nanmedian(L)) > 0.2 * np.nanmedian(L)
            J[(sd, a)][bad] = np.nan; J[(sd, b)][bad] = np.nan
    ang = {k: prep(v) for k, v in angles_from(lambda sd, k: J[(sd, k)]).items()}
    acts = list(np.atleast_1d(mv.motions_list)); f30 = np.atleast_2d(mv.flags30)
    return ang, {a: (int(f30[i, 0]) - 1, int(f30[i, 1]) - 1) for i, a in enumerate(acts)}


def angles_from(get):
    return {
        "knee": np.nanmean([180 - angle_at(get(s, "hip"), get(s, "kn"), get(s, "an")) for s in "LR"], axis=0),
        "elbow": np.nanmean([180 - angle_at(get(s, "sh"), get(s, "el"), get(s, "wr")) for s in "LR"], axis=0),
    }


def load(cond, s, flip=False, rtm=False):
    p = (RTMDIR if rtm else MPDIR) / cond / f"S{s}{'_flip' if flip else ''}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    img = z["img"].astype(float).copy()
    sx, sy = 1920.0 / float(z["width"]), 1080.0 / float(z["height"])   # to native pixels
    img[:, :, 0] *= sx; img[:, :, 1] *= sy
    world = z["world"].astype(float)
    if flip:                                            # extractor un-mirrored coordinates; swap L/R labels here
        img, world = img[:, SWAP], world[:, SWAP]
    return dict(img=img, world=world, vis=img[:, :, 3], det=~np.isnan(img[:, 0, 0]))


def ensemble(a, b):
    """Per-frame mean of original and swapped-flip estimates; a single available estimate is used alone."""
    if b is None:
        return a
    out = {}
    for k in ("img", "world", "vis"):
        out[k] = np.nanmean(np.stack([a[k], b[k]]), axis=0)
    out["det"] = a["det"] | b["det"]
    return out


def pipelines(o, f, torso_px, space):
    """Return {pipeline: dict(angles={knee, elbow}, lm=(T,12,2) native px or None)}."""
    get_img = lambda L: (lambda sd, k: L[:, MPI[sd][k], :2])
    res = {}
    for name in (["B"] if RTM else ["B", "A1", "A2", "P"]):
        src = o if name in ("B", "A1") else ensemble(o, f)
        smooth = name in ("A1", "P")
        if space == "world":
            W = src["world"]
            if smooth:
                W = W.copy()
                vis = np.repeat(src["vis"][:, LIMB, None], 3, axis=2).reshape(len(W), -1)
                W[:, LIMB] = rts(W[:, LIMB].reshape(len(W), -1), vis).reshape(len(W), len(LIMB), 3)
                ang = angles_from(lambda sd, k: W[:, MPI[sd][k]])
            else:
                ang = {k: prep(v) for k, v in angles_from(lambda sd, k: W[:, MPI[sd][k]]).items()}
        else:                                           # 2D image angles (second-estimator check)
            ang = {k: prep(v) for k, v in angles_from(get_img(src["img"])).items()}
        lm = None
        if name in ("B", "P"):                          # landmark trajectories for the landmark-error outcome
            X = src["img"][:, LIMB, :2].reshape(len(src["img"]), -1)
            if smooth:
                vis = np.repeat(src["vis"][:, LIMB, None], 2, axis=2).reshape(len(X), -1)
                X = rts(X / torso_px, vis, Q_ACC / TORSO_NOMINAL ** 2, R_BASE / TORSO_NOMINAL ** 2) * torso_px
            else:
                X = np.stack([prep(X[:, j]) for j in range(X.shape[1])], 1)
            lm = X.reshape(len(X), len(LIMB), 2)
        res[name] = dict(ang=ang, lm=lm)
    return res


# ------------------------------------------------------------------------------------------------------- sync
def sync(video, ref, maxlag=1200):
    """video index = mocap index + lag. Returns lag, r, next-best local-max r outside the main lobe."""
    lags = np.arange(-maxlag, maxlag + 1); r = np.full(len(lags), np.nan)
    nmin = 0.5 * np.isfinite(ref).sum()
    for i, L in enumerate(lags):
        lo, hi = max(0, -L), min(len(ref), len(video) - L)
        if hi - lo <= 0:
            continue
        x, y = video[lo + L:hi + L], ref[lo:hi]
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() >= nmin:
            r[i] = np.corrcoef(x[m], y[m])[0, 1]
    if np.all(np.isnan(r)):
        return 0, np.nan, np.nan
    rr = np.where(np.isfinite(r), r, -np.inf)
    b = int(np.argmax(rr)); lo = b; hi = b
    while lo > 0 and rr[lo - 1] < rr[lo]:
        lo -= 1
    while hi < len(rr) - 1 and rr[hi + 1] < rr[hi]:
        hi += 1
    peaks = [rr[i] for i in range(1, len(rr) - 1) if (i < lo or i > hi) and rr[i] >= rr[i - 1] and rr[i] >= rr[i + 1]
             and np.isfinite(rr[i])]
    return int(lags[b]), float(r[b]), (max(peaks) if peaks else np.nan)


# --------------------------------------------------------------------------------------------------- per subject
def subject(s, ref, segs, lag, rtm=False):
    space = "img" if RTM else "world"
    nat = load("native", s, rtm=rtm)
    nat_f = None if rtm else load("native", s, True)
    if nat is None or (not rtm and nat_f is None):
        return [], []
    # torso length (native, B landmarks): mid-shoulder to mid-hip, median over frames
    I = nat["img"]
    torso = np.nanmedian(np.linalg.norm((I[:, 11, :2] + I[:, 12, :2]) / 2 - (I[:, 23, :2] + I[:, 24, :2]) / 2, axis=1))
    out = {}
    det = {}
    for c in CONDS:
        o = load(c, s, rtm=rtm)
        f = None if rtm else load(c, s, True)
        if o is None or (not rtm and f is None):
            continue
        out[c] = pipelines(o, f, torso, space)
        det[c] = (o["det"].mean(), (o["det"] | f["det"]).mean() if f is not None else np.nan)
    if "native" not in out:
        return [], []
    units, lms = [], []
    n_nat = len(out["native"]["B"]["ang"]["knee"])
    for c, pipes in out.items():
        for pname, d in pipes.items():
            if d["lm"] is not None:
                A, Bn = d["lm"], out["native"][pname]["lm"]
                n = min(len(A), len(Bn))
                e = np.linalg.norm(A[:n] - Bn[:n], axis=2).mean(1) / torso
                lms.append(dict(subject=s, cond=c, pipeline=pname, lm_err=np.nanmean(e), lm_frames=np.isfinite(e).sum(),
                                det_orig=det[c][0], det_either=det[c][1], n_frames=len(A), n_native=n_nat))
            for act, (a, b) in segs.items():
                grp = "lower" if act in LOWER else ("upper" if act in UPPER else None)
                if grp is None:
                    continue
                ang = "knee" if grp == "lower" else "elbow"
                rr = ref[ang][a:b + 1]
                va, vb = a + lag, b + lag
                x = d["ang"][ang]
                xn = out["native"][pname]["ang"][ang]
                if va < 0 or vb >= min(len(x), len(xn)):
                    continue
                seg, segn = x[va:vb + 1], xn[va:vb + 1]
                ok = np.isfinite(seg).mean() >= 0.8
                both = np.isfinite(seg) & np.isfinite(segn)
                d2 = np.diff(seg, 2)
                units.append(dict(subject=s, action=act, group=grp, angle=ang, cond=c, pipeline=pname,
                                  ref_ok=np.isfinite(rr).mean() >= 0.8,
                                  ref_peak=np.nanmax(rr) if np.isfinite(rr).any() else np.nan,
                                  valid=ok, peak=np.nanmax(seg) if ok else np.nan,
                                  rmse_native=np.sqrt(np.mean((seg[both] - segn[both]) ** 2)) if both.sum() > 10 else np.nan,
                                  jitter=np.sqrt(np.nanmean(d2 ** 2)) if np.isfinite(d2).sum() > 10 else np.nan))
    return units, lms


# ------------------------------------------------------------------------------------------------------- stats
RNG = np.random.default_rng(SEED)


def boot(v, n=NBOOT):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan, np.nan, np.nan
    m = v[RNG.integers(0, len(v), (n, len(v)))].mean(1)
    p = min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean()))
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), p


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - k) * p[i])); adj[i] = run
    return adj


def unit_table(U):
    """Wide table: one row per subject x action x cond with AE per pipeline and dAE vs B-native."""
    U = U[U.ref_ok].copy()
    U["AE"] = (U.peak - U.ref_peak).abs()
    key = ["subject", "action", "angle", "estimator"]
    bn = U[(U.cond == "native") & (U.pipeline == "B")][key + ["AE"]].rename(columns={"AE": "AE_Bnat"})
    U = U.merge(bn, on=key, how="left")
    U["dAE"] = U.AE - U.AE_Bnat
    return U


def summarise(U, L, tag):
    rows = []
    pipes = sorted(U.pipeline.unique(), key="B A1 A2 P".split().index)
    for c in [c for c in CONDS if c in set(U.cond)]:
        r = dict(analysis=tag, cond=c, ladder=LADDER.get(c, "native"))
        for p in pipes:
            d = U[(U.cond == c) & (U.pipeline == p)].dropna(subset=["dAE"])
            subj = d.groupby("subject").dAE.mean()
            m, lo, hi, pv = boot(subj.values)
            r.update({f"dMAE_{p}": m, f"dMAE_{p}_lo": lo, f"dMAE_{p}_hi": hi, f"dMAE_{p}_p": pv,
                      f"n_units_{p}": len(d), f"n_subj_{p}": subj.size,
                      f"MAE_{p}": d.groupby("subject").AE.mean().mean()})
            dd = U[(U.cond == c) & (U.pipeline == p)]
            r[f"rmse_native_{p}"] = dd.groupby("subject").rmse_native.mean().mean()
            r[f"jitter_{p}"] = dd.groupby("subject").jitter.mean().mean()
            if p != "B":                                # paired P/ablation - B (or vs P) per subject
                ref_p = "B" if p == "P" else "P"
                a = U[(U.cond == c) & (U.pipeline == p)].set_index(["subject", "action"]).AE
                b = U[(U.cond == c) & (U.pipeline == ref_p)].set_index(["subject", "action"]).AE
                j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
                diff = (j.a - j.b).groupby(level=0).mean()
                m, lo, hi, pv = boot(diff.values)
                r.update({f"{p}_minus_{ref_p}": m, f"{p}_minus_{ref_p}_lo": lo, f"{p}_minus_{ref_p}_hi": hi,
                          f"{p}_minus_{ref_p}_p": pv})
        # landmark error / detection
        for p in ("B", "P"):
            l = L[(L.cond == c) & (L.pipeline == p)]
            if len(l):
                m, lo, hi, _ = boot(l.lm_err.values)
                r.update({f"lm_{p}": m, f"lm_{p}_lo": lo, f"lm_{p}_hi": hi})
        lb = L[(L.cond == c) & (L.pipeline == "B")]
        lp = L[(L.cond == c) & (L.pipeline == "P")]
        if len(lb) and len(lp):
            j = lb.set_index("subject").lm_err.to_frame("b").join(lp.set_index("subject").lm_err.to_frame("p")).dropna()
            m, lo, hi, pv = boot((j.p - j.b).values)
            r.update({"lmP_minus_B": m, "lmP_minus_B_lo": lo, "lmP_minus_B_hi": hi, "lmP_minus_B_p": pv})
        r["det_orig"] = lb.det_orig.mean() if len(lb) else np.nan
        r["det_orig_min"] = lb.det_orig.min() if len(lb) else np.nan
        r["det_either"] = lb.det_either.mean() if len(lb) else np.nan
        rows.append(r)
    S = pd.DataFrame(rows)
    deg = S.cond != "native"
    for col in ["P_minus_B_p", "lmP_minus_B_p", "A1_minus_P_p", "A2_minus_P_p"]:
        if col in S:
            S.loc[deg, col.replace("_p", "_holm")] = holm(S.loc[deg, col].fillna(1).values)
    return S


def mixed(U):
    import statsmodels.formula.api as smf
    rows = []
    for lad, conds in [("bitrate", BR), ("resolution", RES)]:
        d = U[(U.pipeline == "B") & U.cond.isin(conds)].dropna(subset=["dAE"]).copy()
        if d.cond.nunique() < 2:
            continue
        d["cond"] = pd.Categorical(d.cond, categories=[c for c in conds if c in set(d.cond)])
        full = smf.mixedlm("dAE ~ 0 + C(cond)", d, groups=d.subject).fit(reml=False)
        null = smf.mixedlm("dAE ~ 1", d, groups=d.subject).fit(reml=False)
        lr = 2 * (full.llf - null.llf); df = d.cond.nunique() - 1
        from scipy.stats import chi2
        ci = full.conf_int()
        for k in full.fe_params.index:
            rows.append(dict(ladder=lad, term=k, coef=full.fe_params[k], lo=ci.loc[k, 0], hi=ci.loc[k, 1],
                             LR=lr, df=df, p_LR=chi2.sf(lr, df), n_units=len(d), n_subj=d.subject.nunique()))
    return pd.DataFrame(rows)


def threshold(S):
    out = {}
    for lad, conds in [("bitrate", BR), ("resolution", RES)]:
        ok_level = None
        for c in conds:                                 # ordered high -> low quality
            r = S[S.cond == c]
            if len(r) == 0 or not (r.dMAE_B_hi.iloc[0] < 2.0):
                break
            ok_level = c
        out[lad] = ok_level
    return out


# -------------------------------------------------------------------------------------------------------- main
def main():
    warnings.filterwarnings("ignore")
    if not TEST and not RTM:
        n = len(list(MPDIR.glob("*/*.npz")))
        if n < 682:
            sys.exit(f"only {n}/682 MediaPipe files present; final run refused (use --test)")
    sync_rows, U, L, n_pass = [], [], [], 0
    for s in CAND:
        if n_pass >= 30:
            break
        try:
            ref, segs = mocap(s)
        except Exception as e:
            sync_rows.append(dict(subject=s, status=f"no usable mocap ({type(e).__name__})")); continue
        nat = load("native", s)
        if nat is None:
            sync_rows.append(dict(subject=s, status="no native video output")); continue
        kn = prep(angles_from(lambda sd, k: nat["world"][:, MPI[sd][k]])["knee"])
        lag, r, r2 = sync(kn, ref["knee"])
        ok = np.isfinite(r) and r >= 0.7 and (not np.isfinite(r2) or r - r2 >= 0.1)
        sync_rows.append(dict(subject=s, lag=lag, lag_s=lag / FS, r=r, next_r=r2, passed=ok,
                              status="pass" if ok else "fail", n_video=len(kn), n_mocap30=len(ref["knee"])))
        if not ok:
            continue
        n_pass += 1
        for est in ([False, True] if RTM else [False]):       # RTM mode: MediaPipe 2D and RTMPose 2D
            u, l = subject(s, ref, segs, lag, rtm=est)
            for x in u + l:
                x["estimator"] = "rtmpose" if est else "mediapipe"
            U += u; L += l
        print(f"S{s}: lag {lag} r {r:.3f} next {r2:.3f} units {len(u)}", flush=True)
    sy = pd.DataFrame(sync_rows); sy.to_csv(OUT / "sync.csv", index=False)
    U = unit_table(pd.DataFrame(U)); L = pd.DataFrame(L)
    U.to_csv(OUT / "units.csv", index=False); L.to_csv(OUT / "landmarks.csv", index=False)
    print(f"passing sync: {int(sy.passed.fillna(False).sum())} / {len(sy)} tried")

    allS = []
    if RTM:
        for est in ("mediapipe", "rtmpose"):
            allS.append(summarise(U[U.estimator == est], L[L.estimator == est], est))
    else:
        allS.append(summarise(U, L, "primary"))
    if not RTM:
        # S1: complete-case units (valid at all conditions, B pipeline)
        v = U[U.pipeline == "B"].groupby(["subject", "action"]).apply(
            lambda g: g.valid.all() and g.cond.nunique() == U.cond.nunique())
        keep = v[v].index
        Uc = U.set_index(["subject", "action"]).loc[lambda d: d.index.isin(keep)].reset_index()
        allS.append(summarise(Uc, L, "S1_complete_case"))
        U8 = U[U.subject.isin(ORIG8)]
        allS.append(summarise(U8, L[L.subject.isin(ORIG8)], "S2_original8"))
        mixed(U).to_csv(OUT / "mixed_model.csv", index=False)
    S = pd.concat(allS); S.to_csv(OUT / "summary.csv", index=False)
    if RTM:
        print(S[["analysis", "cond", "dMAE_B", "dMAE_B_lo", "dMAE_B_hi", "n_units_B", "lm_B", "lm_B_lo", "lm_B_hi",
                 "det_orig"]].round(3).to_string(index=False))
        return
    P = S[S.analysis == "primary"]
    if not RTM:
        th = threshold(P)
        deg = P[P.cond != "native"]
        low = P[P.cond.isin(["br0.125", "res240"])]
        go_dose = bool(((low.dMAE_B_lo > 0) | (low.dMAE_B_hi < 0)).any())
        n_win = int(((deg.P_minus_B_holm < 0.05) & (deg.P_minus_B < 0)).sum())
        dec = dict(threshold_bitrate=th["bitrate"], threshold_resolution=th["resolution"],
                   go_dose_response=go_dose, P_beats_B_n_conditions=n_win,
                   n_subjects_sync=int(sy.passed.fillna(False).sum()))
        pd.Series(dec).to_csv(OUT / "decision.csv", header=False)
        print(dec)
    cols = ["cond", "dMAE_B", "dMAE_B_lo", "dMAE_B_hi", "n_units_B", "n_subj_B", "lm_B", "det_orig"]
    cols += [c for c in ["P_minus_B", "P_minus_B_lo", "P_minus_B_hi", "lmP_minus_B"] if c in P]
    print(P[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
