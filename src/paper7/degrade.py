"""Paper 8: create the 10 video-quality conditions from MoVi CP1 phone videos (plan v0.1).
native = original file (not re-encoded); bitrate ladder at 720p (2.0/1.0/0.5/0.25/0.125 Mbps); resolution ladder at
CRF 18 (1080/720/480/360/240 lines). libx264, preset medium, yuv420p, Lanczos scaling, audio dropped, fps unchanged.
Outputs: results/paper7/videos/<condition>/F_CP1_Subject_<s>.mp4 ; restartable (existing files skipped).
"""
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[2]
FF = imageio_ffmpeg.get_ffmpeg_exe()
SRC = ROOT / "data" / "movi" / "raw"
OUT = ROOT / "results" / "paper7" / "videos"
# plan v0.2: CP1 subjects numbered <= 33 that are on disk (first 30 passing sync are analysed; selection by number only)
SUBJ = sorted(int(re.search(r"Subject_(\d+)", p.name).group(1)) for p in SRC.glob("F_CP1_Subject_*.mp4")
              if int(re.search(r"Subject_(\d+)", p.name).group(1)) <= 33)
COND = {f"br{b}": ["-vf", "scale=-2:720:flags=lanczos", "-b:v", f"{b}M", "-maxrate", f"{1.5 * float(b):g}M",
                    "-bufsize", f"{2 * float(b):g}M"]
        for b in ("2.0", "1.0", "0.5", "0.25", "0.125")}
COND.update({f"res{h}": ["-vf", f"scale=-2:{h}:flags=lanczos", "-crf", "18"] for h in (1080, 720, 480, 360, 240)})


def job(args):
    cond, s = args
    src = SRC / f"F_CP1_Subject_{s}.mp4"; dst = OUT / cond / src.name
    if dst.exists():
        return f"skip {cond} {s}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.mp4")
    cmd = [FF, "-y", "-loglevel", "error", "-i", str(src), *COND[cond], "-c:v", "libx264", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-an", str(tmp)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode == 0:
        tmp.replace(dst); return f"ok {cond} {s}"
    return f"FAILED {cond} {s}: {p.stderr[-200:]}"


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    jobs = [(c, s) for c in COND for s in SUBJ]
    with ThreadPoolExecutor(workers) as ex:
        for m in ex.map(job, jobs):
            print(m, flush=True)
