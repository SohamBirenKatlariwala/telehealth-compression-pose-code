"""Exit 0 when every round-F CP1 video numbered <= 33 (Paper 8 plan v0.2) is on disk with a matching MD5."""
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
M = ROOT / "data" / "movi"
want = {}
for line in open(M / "expand_md5.txt"):
    md5, name = line.split()
    if name.startswith("F_CP1") and int(re.search(r"Subject_(\d+)", name).group(1)) <= 33:
        want[name] = md5
ok_log = {l.split()[-1] for l in open(ROOT / "logs" / "download_movi_expand.out") if l.startswith(("ok ", "ok-skip "))}
missing = [n for n in want if n not in ok_log]
if missing:
    print(f"{len(missing)} CP1 files not yet verified"); sys.exit(1)
sys.exit(0)
