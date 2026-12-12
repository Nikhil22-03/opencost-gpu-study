import json, re, sys, random
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
nb = json.load(open(sys.argv[1], encoding="utf-8")); code = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
start = next(i for i, s in enumerate(code) if s.startswith("import pandas as pd"))
for model in ["point", "avg30"]:
    g = {}; exec(code[0], g)
    out = Path("dry_pipe_out") / model; out.mkdir(parents=True, exist_ok=True); g["OUT"] = out
    t, NV, TL = 1_000_000.0, [], []
    for name, secs, p in g["PHASES"]:
        s0 = t
        for k in range(secs):
            if p is None: u = 0.0
            elif "on_s" in p: u = 1.0 if k % (p["on_s"] + p["off_s"]) < p["on_s"] else 0.0
            else: u = 1.0
            NV.append({"ts": t, "phase": name, "util": u, "power_w": 30 + 40 * u}); t += 1
        TL.append({"phase": name, "start": s0, "end": t, "secs": secs})
        for _ in range(10): NV.append({"ts": t, "phase": name + ":drain", "util": 0.0, "power_w": 30}); t += 1
    nvu = {round(r["ts"]): r["util"] for r in NV}
    exported = []   # exporter refreshes every 30 s
    for ts in range(int(NV[0]["ts"]) + 30, int(t), 30):
        v = nvu.get(ts - 1, 0.0) if model == "point" else sum(nvu.get(x, 0.0) for x in range(ts - 30, ts)) / 30
        exported.append((ts, v))
    EX = []; ph = {round(r["ts"]): r["phase"] for r in NV}; cur = None
    for sec in range(int(NV[0]["ts"]), int(t)):
        while exported and exported[0][0] <= sec: cur = exported.pop(0)
        if cur: EX.append({"ts": sec + 0.3, "phase": ph.get(sec, "done"), "value": cur[1], "exp_ts": None})
    prom = [(r["ts"], r["value"]) for r in EX[::15]]           # 15 s scrape
    def promq(q, t_eval=None):
        w = int(re.search(r"\[(\d+)s\]", q).group(1)); vals = [v for ts, v in prom if t_eval - w < ts <= t_eval]
        if not vals: return []
        if q.startswith("avg("): return [{"value": [t_eval, str(sum(vals) / len(vals))]}]
        if q.startswith("max("): return [{"value": [t_eval, str(max(vals))]}]
        return [{"values": [[0, str(v)] for v in vals]}]
    class P:
        def terminate(self): pass
    g.update(NV=NV, EX=EX, TIMELINE=TL, REQ=[{"phase": "x", "start": 0, "end": 1, "ok": True}], promq=promq, UTIL="DCGM_FI_DEV_GPU_UTIL_RATIO",
             UTIL_SCALE=1.0, ENV={}, EXP=P(), PROM=P(), MODEL="m", PROM_SCRAPE="15s")
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for s in code[start:]: exec(s, g)
    V = g["VERDICT"]; print({k: V[k] for k in ["verdict","mae_point","mae_avg30","best_lag_point_s","bursty_values_between_0.1_and_0.9","refreshes","changes_on_grid_frac"] if k in V})
    pass
    print(g["oc"][["nvml_mean_1s", "opencost_avg", "opencost_max", "prom_samples"]].round(3).to_string())
