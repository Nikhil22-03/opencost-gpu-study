"""Dry runs of pipeline_long.ipynb without a GPU.

python dry_long.py NOTEBOOK analysis   # analysis cells on a synthetic 7,500 s run (30 s point-sampled exporter)
python dry_long.py NOTEBOOK loadgen    # the load generator against a fake completions server, short schedule
"""
import asyncio, contextlib, io, json, random, re, sys, threading, time
from pathlib import Path
import matplotlib; matplotlib.use("Agg")

nb = json.load(open(sys.argv[1], encoding="utf-8"))
code = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
mode = sys.argv[2]
cfg = next(s for s in code if s.startswith("import os, sys"))
loadgen = next(s for s in code if s.startswith("import aiohttp"))
run = next(s for s in code if s.startswith("def _run():"))
first_analysis = next(i for i, s in enumerate(code) if s.startswith("import pandas as pd"))


class P:
    def terminate(self): pass


if mode == "analysis":
    g = {}; exec(cfg, g)
    out = Path("dry_long_out"); out.mkdir(exist_ok=True); g["OUT"] = out
    rnd = random.Random(1)
    t, NV, TL = 1_000_000.0, [], []
    for name, secs, p in g["SEGMENTS"]:
        s0 = t
        for k in range(secs):
            if p is None: u = 0.0
            elif p["kind"] == "periodic": u = 1.0 if k % (p["on_s"] + p["off_s"]) < p["on_s"] else 0.0
            else: u = 1.0 if rnd.random() < min(1.0, p["rate"] * 0.5) else 0.0
            NV.append({"ts": t, "phase": name, "util": u, "power_w": 30 + 40 * u}); t += 1
        TL.append({"phase": name, "kind": "idle" if p is None else p["kind"], "rate": (p or {}).get("rate"), "start": s0, "end": t, "secs": secs})
    nvu = {round(r["ts"]): r["util"] for r in NV}
    exported = [(ts, nvu.get(ts - 1, 0.0)) for ts in range(int(NV[0]["ts"]) + 30, int(t), 30)]   # point sample every 30 s
    EX, ph, cur = [], {round(r["ts"]): r["phase"] for r in NV}, None
    for sec in range(int(NV[0]["ts"]), int(t)):
        while exported and exported[0][0] <= sec: cur = exported.pop(0)
        if cur: EX.append({"ts": sec + 0.3, "phase": ph.get(sec, "done"), "value": cur[1], "exp_ts": None})
    prom = [(r["ts"], r["value"]) for r in EX[::15]]                                                 # 15 s scrape
    def promq(q, t_eval=None):
        w = int(re.search(r"\[(\d+)s\]", q).group(1)); vals = [v for ts, v in prom if t_eval - w < ts <= t_eval]
        if not vals: return []
        if q.startswith("avg("): return [{"value": [t_eval, str(sum(vals) / len(vals))]}]
        if q.startswith("max("): return [{"value": [t_eval, str(max(vals))]}]
        return [{"values": [[0, str(v)] for v in vals]}]
    g.update(NV=NV, EX=EX, TIMELINE=TL, REQ=[{"phase": "x", "start": 0, "end": 1, "ok": True}], promq=promq,
             UTIL="DCGM_FI_DEV_GPU_UTIL_RATIO", UTIL_SCALE=1.0, ENV={}, EXP=P(), PROM=P(), DROPPED={})
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for s in code[first_analysis:]: exec(s, g)
    import pandas as pd
    pd.set_option("display.width", 200)
    print(g["wstats"].round(3).to_string())
    print({k: g["VERDICT"][k] for k in ["verdict", "mae_point", "mae_avg30"]})
    print("files:", sorted(p.name for p in out.iterdir()))

elif mode == "loadgen":
    from aiohttp import web
    async def completions(request):
        body = await request.json()
        await asyncio.sleep(0.05 + body["max_tokens"] / 2000)
        return web.json_response({"choices": [{"text": "x"}]})
    def serve():
        loop = asyncio.new_event_loop(); asyncio.set_event_loop(loop)
        app = web.Application(); app.router.add_post("/v1/completions", completions)
        runner = web.AppRunner(app); loop.run_until_complete(runner.setup())
        loop.run_until_complete(web.TCPSite(runner, "127.0.0.1", 8000).start()); loop.run_forever()
    threading.Thread(target=serve, daemon=True).start(); time.sleep(1)
    g = {}; exec(cfg.replace('OUT.mkdir(parents=True, exist_ok=True)', 'None'), g)
    g["SEGMENTS"] = [("warm_idle", 1, None), ("r00_heavy", 4, dict(kind="open", rate=40.0)), ("r01_idle", 1, None),
                     ("r02_sparse", 3, dict(kind="open", rate=1.0)),
                     ("bursty_5on10_long", 5, dict(kind="periodic", concurrency=4, prompt_tokens=64, max_tokens=64, on_s=1, off_s=2)),
                     ("idle_end", 1, None)]
    g["INFLIGHT_CAP"] = 8
    g.update(PHASE={"name": "setup"}, prompt_of=lambda n: "p" * 10, SERVER=P(), STOP=threading.Event())
    exec(loadgen, g)
    t0 = time.time(); exec(run.replace("time.sleep(45)", "time.sleep(0)"), g)
    import collections
    print("elapsed %.1f s" % (time.time() - t0))
    print("timeline:", [(r["phase"], r["kind"], round(r["end"] - r["start"], 1)) for r in g["TIMELINE"]])
    print("requests per phase:", dict(collections.Counter(r["phase"] for r in g["REQ"])))
    print("failed:", [r for r in g["REQ"] if not r["ok"]][:3])
    print("dropped:", g["DROPPED"], "| max_tokens range:", min(r["max_tokens"] for r in g["REQ"]), max(r["max_tokens"] for r in g["REQ"]))
