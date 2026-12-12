"""Re-run the notebook's analysis cells on the CSVs a finished run saved: python reanalyse.py NOTEBOOK RUN_DIR"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import pandas as pd

nb_path, run = sys.argv[1], Path(sys.argv[2])
code = [c["source"] for c in json.load(open(nb_path, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
first = next(i for i, s in enumerate(code) if s.startswith("import pandas as pd"))
summary = json.loads((run / "summary.json").read_text())
g = {}
exec(code[0], g)                                   # configuration: PHASES etc.
out = run / "reanalysis"; out.mkdir(exist_ok=True)
def rows(f):
    p = run / f
    return pd.read_csv(p).to_dict("records") if p.stat().st_size > 2 else []
g.update(OUT=out, ENV=summary["env"], SERVER_CMD=summary["server_cmd"], USE_DCGM=summary["env"].get("dcgm_profiling", False),
         ROWS={"nvml": rows("samples_nvml.csv"), "dcgm": rows("samples_dcgm.csv"), "vllm": rows("samples_vllm.csv")},
         REQUESTS=rows("requests.csv"), TRAIN_STEPS=rows("train_steps.csv"), TIMELINE=rows("timeline.csv"))
for s in code[first:]:
    exec(s, g)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(g["per_phase"].round(3).to_string()); print(g["oc"].round(3).to_string())
