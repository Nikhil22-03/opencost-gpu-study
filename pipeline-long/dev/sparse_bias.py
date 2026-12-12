"""Where does the random-traffic bias of OpenCost's avg query come from, and is it larger than sampling noise?

python sparse_bias.py RUN_DIR [RUN_DIR ...]      # e.g. ../output/v1 ../output/v2

For each run (a pipeline_long.ipynb output folder) it prints:
- the random-part bias at each window length (from summary.json),
- each regime's share of that bias (per-segment error x length / random-part length),
- for sparse segments: the exported values against NVML at the same second and against the NVML 1 s mean, with the
  standard error of a mean of n point samples of a 0/1 signal.
Then the same sparse check pooled over all runs.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd


def load(d):
    d = Path(d)
    s = json.loads((d / "summary.json").read_text())
    ex = pd.read_csv(d / "exported_values.csv")
    nv = pd.read_csv(d / "nvml.csv").sort_values("ts")
    tl = pd.read_csv(d / "timeline.csv")
    oc = pd.read_csv(d / "opencost_queries.csv")
    return s, ex, nv, tl, oc


def regime(phase, prev_kind):
    k = phase.split("_", 1)[1] if phase[:1] == "r" and phase[1:3].isdigit() else phase
    if k == "idle":
        return "idle after busy" if prev_kind in ("moderate", "heavy") else "idle after idle/sparse"
    return k


def sparse_check(ex, nv, tl):
    ts, u = nv.ts.values, nv.util.values
    rows = []
    for r in tl[tl.phase.str.contains("sparse")].itertuples():
        e = ex[(ex.t > r.start) & (ex.t <= r.end)]
        m = (ts > r.start) & (ts <= r.end)
        pts = [u[np.abs(ts - t).argmin()] for t in e.t]
        rows.append({"phase": r.phase, "n": len(e), "exported_mean": e.value.mean(), "nvml_point_mean": np.mean(pts),
                     "nvml_1s_mean": u[m].mean(), "match_point": int(np.sum(np.round(e.value.values) == np.round(pts))),
                     "secs": r.end - r.start})
    return pd.DataFrame(rows)


def se_line(df):
    n = int(df.n.sum())
    truth = float(np.average(df.nvml_1s_mean, weights=df.secs))
    exp = float(np.average(df.exported_mean, weights=df.n))
    se = float(np.sqrt(truth * (1 - truth) / n))
    return (f"n={n}  exported mean {exp:.3f}  NVML 1 s mean {truth:.3f}  diff {exp - truth:+.3f}  "
            f"SE {se:.3f}  z {(exp - truth) / se:+.2f}  exported == NVML point: {int(df.match_point.sum())}/{n}")


def main(dirs):
    pooled = []
    for d in dirs:
        s, ex, nv, tl, oc = load(d)
        print(f"=== {d}  seeds {s.get('seeds', 'schedule 4260, request 7 (v1)')}")
        ws = pd.DataFrame(s["window_stats"])
        print(ws[ws.part == "random"][["W_min", "n", "bias", "mae", "p95_abs"]].round(4).to_string(index=False))
        rnd = oc[oc.phase.str.match(r"r\d\d_")].copy()
        total = rnd.window_s.sum()
        prev = [None] + [p.split("_", 1)[1] for p in rnd.phase][:-1]
        rnd["regime"] = [regime(p, k) for p, k in zip(rnd.phase, prev)]
        rnd["contrib"] = rnd.err * rnd.window_s / total
        g = rnd.groupby("regime").agg(segments=("phase", "size"), secs=("window_s", "sum"), contrib=("contrib", "sum"))
        print(g.round(4).to_string())
        print(f"sum of contributions {rnd.contrib.sum():+.4f} (whole random part, from summary: "
              f"{ws[ws.part == 'random'].bias.iloc[-1]:+.4f})")
        sp = sparse_check(ex, nv, tl)
        print(sp.round(3).to_string(index=False))
        print("sparse:", se_line(sp))
        pooled.append(sp)
    if len(pooled) > 1:
        print("=== pooled sparse:", se_line(pd.concat(pooled)))


if __name__ == "__main__":
    main(sys.argv[1:])
