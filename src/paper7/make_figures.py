"""Paper 7 figures (no video frames: MoVi licence). Fig. 2 dose-response of dMAE for B and P; Fig. 3 skeleton-only
drawing of one frame at native, 0.125 Mbit/s and 240 lines (MediaPipe image landmarks, rescaled to native pixels).
Usage: python src/paper7/make_figures.py [analysis_dir]"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from figstyle import BLUE, INK, INK2, MUTED, ORANGE, W1, save  # noqa: E402

A = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "paper7" / "analysis"
OUT = ROOT / "figures" / "paper7"
S = pd.read_csv(A / "summary.csv"); S = S[S.analysis == "primary"].set_index("cond")

# ---------------------------------------------------------------- Fig. 2: dose-response
LAD = [("Bitrate at 720p (Mbit/s)", ["native", "br2.0", "br1.0", "br0.5", "br0.25", "br0.125"],
        ["native", "2.0", "1.0", "0.5", "0.25", "0.125"]),
       ("Resolution, CRF 18 (lines)", ["native", "res1080", "res720", "res480", "res360", "res240"],
        ["native", "1080", "720", "480", "360", "240"])]
fig, axs = plt.subplots(1, 2, figsize=(W1, 1.9), sharey=True)
for ax, (title, conds, labs) in zip(axs, LAD):
    x = np.arange(len(conds))
    for p, col, mk, off in [("B", BLUE, "o", -0.1), ("P", ORANGE, "s", 0.1)]:
        m = S.loc[conds, f"dMAE_{p}"].values
        lo, hi = S.loc[conds, f"dMAE_{p}_lo"].values, S.loc[conds, f"dMAE_{p}_hi"].values
        ax.errorbar(x + off, m, yerr=[m - lo, hi - m], color=col, marker=mk, ms=3.2, lw=1.1, capsize=1.5,
                    label={"B": "standard (B)", "P": "proposed (P)"}[p])
    ax.axhline(0, color=INK2, lw=0.6)
    ax.axhline(2, color=MUTED, lw=0.6, ls="--")
    ax.set_xticks(x, labs, rotation=45, fontsize=6.5)
    ax.set_xlabel(title, fontsize=7)
axs[0].set_ylabel(r"$\Delta$MAE vs native B (deg)", fontsize=7)
axs[0].text(0.02, 2.05, "2$^\\circ$ criterion", color=MUTED, fontsize=6, va="bottom", transform=axs[0].get_yaxis_transform())
axs[1].legend(loc="upper left", fontsize=6.3, handlelength=1.4)
fig.tight_layout(w_pad=0.6)
save(fig, OUT, "fig2_dose_response")

# ---------------------------------------------------------------- Fig. 3: skeleton-only drawing
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
         (24, 26), (26, 28)]
s, frame = 1, None
Z = {}
for c in ("native", "br0.125", "res240"):
    z = np.load(ROOT / "results" / "paper7" / "mediapipe" / c / f"S{s}.npz")
    I = z["img"][:, :, :2].copy(); I[:, :, 0] *= 1920 / float(z["width"]); I[:, :, 1] *= 1080 / float(z["height"])
    Z[c] = I
# frame with the largest native-vs-res240 limb-landmark shift among fully detected frames (illustrative only)
idx = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
n = min(len(v) for v in Z.values())
d = np.linalg.norm(Z["res240"][:n, idx] - Z["native"][:n, idx], axis=2).mean(1)
d[~np.isfinite(d)] = -1
frame = int(np.argmax(d))
fig, axs = plt.subplots(1, 3, figsize=(W1, 1.55))
P = Z["native"][frame, idx]
cx, cy = np.nanmean(P[:, 0]), np.nanmean(P[:, 1]); half = 0.62 * np.nanmax(np.ptp(P, axis=0))
for ax, (c, lab) in zip(axs, [("native", "native"), ("br0.125", "0.125 Mbit/s"), ("res240", "240 lines")]):
    for (a, b) in EDGES:
        ax.plot(Z["native"][frame, [a, b], 0], Z["native"][frame, [a, b], 1], color=MUTED, lw=1.0, alpha=0.6)
        if c != "native":
            ax.plot(Z[c][frame, [a, b], 0], Z[c][frame, [a, b], 1], color=ORANGE, lw=1.1)
    ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy + half, cy - half); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(lab, fontsize=7, color=INK, loc="center")
fig.tight_layout(w_pad=0.2)
save(fig, OUT, "fig3_skeleton")
print("frame", frame, "shift px", round(float(d[frame]), 1))

# ---------------------------------------------------------------- Fig. 4: secondary outcomes (landmark shift, jitter)
order = ["native", "br2.0", "br1.0", "br0.5", "br0.25", "br0.125", "res1080", "res720", "res480", "res360", "res240"]
labs = ["nat.", "2.0", "1.0", "0.5", "0.25", "0.125", "1080", "720", "480", "360", "240"]
fig, axs = plt.subplots(1, 2, figsize=(W1, 1.75))
x = np.arange(len(order)); xs = np.r_[x[:6], x[6:] + 0.6]
for p, col, mk in [("B", BLUE, "o"), ("P", ORANGE, "s")]:
    m = 100 * S.loc[order, f"lm_{p}"].values
    lo, hi = 100 * S.loc[order, f"lm_{p}_lo"].values, 100 * S.loc[order, f"lm_{p}_hi"].values
    axs[0].errorbar(xs, m, yerr=[m - lo, hi - m], color=col, marker=mk, ms=2.8, lw=0, elinewidth=0.9, capsize=1.2,
                    label=p)
    axs[1].plot(xs, S.loc[order, f"jitter_{p}"].values, color=col, marker=mk, ms=2.8, lw=0, label=p)
axs[0].set_ylabel("landmark shift (% torso)", fontsize=7)
axs[1].set_ylabel("jitter (deg/frame$^2$)", fontsize=7)
for ax in axs:
    ax.set_xticks(xs, labs, rotation=60, fontsize=5.8)
    ax.axvline(5.8, color=MUTED, lw=0.5)
    ax.tick_params(axis="y", labelsize=6.5)
axs[0].text(2.5, 0.98, "Mbit/s", transform=axs[0].get_xaxis_transform(), ha="center", va="top", fontsize=6, color=INK2)
axs[0].text(8.6, 0.98, "lines", transform=axs[0].get_xaxis_transform(), ha="center", va="top", fontsize=6, color=INK2)
axs[0].legend(loc="center left", bbox_to_anchor=(0.0, 0.62), fontsize=6.3, handletextpad=0.2)
fig.tight_layout(w_pad=0.8)
save(fig, OUT, "fig4_secondary")
