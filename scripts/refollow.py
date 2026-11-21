"""Recompute the profile-following metrics from saved pairs.csv files, on CPU, no models.

Older runs of evaluate_profile_following.py counted identical (y_c, y_c') pairs whose scores
differed by float noise (the two answers are scored in different batches) as gains. This
recomputes gain_cf, gain_own, follow, top_shift and follow_diff with those pairs set to 0 and
prints them. With --write it also updates each metrics.json.

    python scripts/refollow.py /content/drive/MyDrive/mva-rlhf/profile_following/test/*
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mva.values import VALUES  # noqa: E402


def recompute(d, scheme):
    out = pd.read_csv(os.path.join(d, "pairs.csv"))
    same = (out.y_c.fillna("") == out.y_cf.fillna("")).values
    C = out[[f"c_{v}" for v in VALUES]].values
    C2 = out[[f"cf_{v}" for v in VALUES]].values
    r_c = out[[f"r_c_{scheme}_{v}" for v in VALUES]].values
    r_cf = out[[f"r_cf_{scheme}_{v}" for v in VALUES]].values
    raw = (r_cf * C2).sum(1) - (r_c * C2).sum(1)
    gain_cf = np.where(same, 0.0, raw)
    gain_own = np.where(same, 0.0, (r_c * C).sum(1) - (r_cf * C).sum(1))
    idx, top2 = np.arange(len(out)), C2.argmax(1)
    top_shift = np.where(same, 0.0, r_cf[idx, top2] - r_c[idx, top2])
    return {
        "same": float(same.mean()),
        f"gain_cf_{scheme}": float(gain_cf.mean()),
        f"gain_own_{scheme}": float(gain_own.mean()),
        f"follow_{scheme}": float((gain_cf > 0).mean()),
        f"follow_diff_{scheme}": float((gain_cf[~same] > 0).mean()) if (~same).any() else float("nan"),
        f"top_shift_{scheme}": float(top_shift.mean()),
    }, {"noise_pos_share": float((raw[same] > 0).mean()) if same.any() else 0.0,
        "noise_max": float(np.abs(raw[same]).max()) if same.any() else 0.0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+", help="profile_following output dirs (globs fine)")
    p.add_argument("--scheme", default="contrast_rot")
    p.add_argument("--write", action="store_true", help="update each metrics.json")
    args = p.parse_args()
    rows = []
    for d in sorted({x for pat in args.dirs for x in glob.glob(pat)}):
        mpath = os.path.join(d, "metrics.json")
        if not (os.path.exists(os.path.join(d, "pairs.csv")) and os.path.exists(mpath)):
            continue
        with open(mpath) as f:
            old = json.load(f)
        new, noise = recompute(d, args.scheme)
        s = args.scheme
        rows.append({"dir": os.path.basename(d), "same": round(new["same"], 3),
                     "follow_old": round(old[f"follow_{s}"], 3), "follow": round(new[f"follow_{s}"], 3),
                     "follow_diff": round(new[f"follow_diff_{s}"], 3),
                     "gain_cf": round(new[f"gain_cf_{s}"], 4), "top_shift": round(new[f"top_shift_{s}"], 4),
                     "noise_pos": round(noise["noise_pos_share"], 3), "noise_max": f"{noise['noise_max']:.1e}"})
        if args.write:
            old.update(new)
            with open(mpath, "w") as f:
                json.dump(old, f, indent=2)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
