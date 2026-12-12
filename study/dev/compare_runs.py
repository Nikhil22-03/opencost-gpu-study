"""Compare per-phase results across runs: python compare_runs.py OUTPUT_DIR [run ...]"""
import json, sys
from pathlib import Path
import pandas as pd

out = Path(sys.argv[1]); runs = sys.argv[2:] or sorted(p.name for p in out.iterdir() if p.is_dir())
cols = ["activity_mean", "tok_s_mean", "prompt_tok_s_mean", "train_tok_s_mean", "sm_clock_mhz_mean", "power_w_mean"]
frames = {}
for r in runs:
    f = out / r / "reanalysis" / "summary.json"          # v1 was re-analysed with the fixed cells
    f = f if f.exists() else out / r / "summary.json"
    if not f.exists():
        continue
    s = json.loads(f.read_text())
    pp = pd.DataFrame(s["per_phase"]).T
    frames[f"{r} ({s['model'].split('/')[-1]})"] = pp.reindex(columns=cols)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
for c in cols:
    t = pd.DataFrame({k: v[c] for k, v in frames.items()})
    if t.notna().any().any():
        print(f"\n== {c}"); print(t.round(3 if c == "activity_mean" else 0).to_string())
