"""Run the analysis cells of the study notebook on synthetic sampler data (no GPU needed)."""
import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

nb = json.load(open(sys.argv[1], encoding="utf-8"))
code = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
config_cell = code[0]
first_analysis = next(i for i, s in enumerate(code) if s.startswith("import pandas as pd"))

for use_dcgm in (True, False):
    g = {}
    exec(config_cell, g)
    g["OUT"] = Path(sys.argv[2]) / ("dcgm" if use_dcgm else "nvml")
    g["OUT"].mkdir(parents=True, exist_ok=True)
    g.update(USE_DCGM=use_dcgm, ENV={"gpus": "synthetic"}, SERVER_CMD=["vllm", "synthetic"])
    rows = {"nvml": [], "dcgm": [], "vllm": []}
    reqs, train, timeline = [], [], []
    t, gen = 1_000_000.0, 0.0
    level = {"idle_server": 0.0, "c1_decode": 0.9, "c4_decode": 0.95, "c16_decode": 0.98, "c64_decode": 0.99,
             "c16_prefill": 0.99, "bursty_c16": 0.5, "idle_after": 0.0, "train_bs4": 0.85, "train_bs16": 0.97}
    tok = {"c1_decode": 40, "c4_decode": 150, "c16_decode": 500, "c64_decode": 1200, "c16_prefill": 60, "bursty_c16": 250}
    for name, kind, p in g["PHASES"]:
        start = t
        for s in range(30):
            a = max(0.0, min(1.0, level[name] + random.uniform(-0.03, 0.03)))
            if name == "bursty_c16" and s % 15 >= 5:
                a = 0.02
            for gpu in (0, 1):
                rows["nvml"].append({"ts": t, "phase": name, "gpu": gpu, "util_gpu": a if gpu == 0 else 0.0,
                                     "util_mem": a / 2, "sm_clock_mhz": 1590, "power_w": 30 + 40 * a, "mem_used_gb": 12, "clock_reasons": 0})
                rows["dcgm"].append({"ts": t, "phase": name, "gpu": gpu, "gpu_util": a, "gr_engine_active": a if gpu == 0 else 0.0,
                                     "sm_active": a * 0.7, "sm_occupancy": a * 0.3, "tensor_active": a * 0.2, "dram_active": a * 0.5})
            if kind != "train":
                gen += tok.get(name, 0) * (1 if a > 0.1 else 0)
                rows["vllm"].append({"ts": t, "phase": name, "running": p.get("concurrency", 0), "waiting": 0,
                                     "kv_cache": 0.1, "gen_tokens_total": gen, "prompt_tokens_total": gen / 4})
                if kind != "idle":
                    reqs.append({"phase": name, "start": t, "end": t + 2, "prompt_tokens": 64, "completion_tokens": 256, "ok": True})
            else:
                train.append({"phase": name, "start": t, "end": t + 0.9, "tokens": p["batch"] * p["seq"], "loss": 5.0})
            t += 1
        timeline.append({"phase": name, "kind": kind, "start": start, "end": t, **p})
        for _ in range(5):
            rows["nvml"].append({"ts": t, "phase": f"{name}:drain", "gpu": 0, "util_gpu": 0.0, "util_mem": 0,
                                 "sm_clock_mhz": 300, "power_w": 20, "mem_used_gb": 12, "clock_reasons": 0})
            t += 1
    g.update(ROWS=rows, REQUESTS=reqs, TRAIN_STEPS=train, TIMELINE=timeline)
    for s in code[first_analysis:]:
        exec(s, g)
    print(f"--- USE_DCGM={use_dcgm}: activity source {g['ACT_SRC']}")
    print(g["per_phase"][["activity_mean", "work_per_active_s"]].round(2).to_string())
    print(g["oc"].loc[["whole_inference_section", "bursty_c16"]].round(3).to_string())
    print(sorted(p.name for p in g["OUT"].iterdir()))
