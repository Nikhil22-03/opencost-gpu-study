#!/usr/bin/env bash
# Push the study notebook to Kaggle once per run, wait for it, download its output before the next push
# (Kaggle keeps only the latest version's output). Usage: run_series.sh LABEL:MODEL [LABEL:MODEL ...]
set -u
K=${KAGGLE_CLI:-kaggle}
R=${KAGGLE_KERNEL:?set KAGGLE_KERNEL=your-username/opencost-gpu-activity-study}
SRC=$(cd "$(dirname "$0")/.." && pwd)
status() { $K kernels status $R 2>&1 | tail -1; }
for spec in "$@"; do
  label=${spec%%:*}; model=${spec#*:}
  work=$(mktemp -d); cp $SRC/gpu_activity_study.ipynb $SRC/kernel-metadata.json "$work"/
  python - "$work/gpu_activity_study.ipynb" "$model" <<'PY'
import json, sys
p, model = sys.argv[1], sys.argv[2]; nb = json.load(open(p, encoding="utf-8")); n = 0
for c in nb["cells"]:
    old = 'MODEL = os.environ.get("STUDY_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")'
    if old in c["source"]:
        c["source"] = c["source"].replace(old, f'MODEL = os.environ.get("STUDY_MODEL", "{model}")'); n += 1
assert n == 1; json.dump(nb, open(p, "w", encoding="utf-8"), indent=1)
PY
  echo "$(date +%H:%M) $label: pushing ($model)"
  $K kernels push -p "$work" --accelerator NvidiaTeslaT4 2>&1 | tail -1
  for i in $(seq 1 20); do s=$(status); case "$s" in *COMPLETE*) sleep 15;; *) break;; esac; done
  echo "$(date +%H:%M) $label: started: $s"
  for i in $(seq 1 240); do s=$(status); case "$s" in *COMPLETE*|*ERROR*|*CANCEL*|*FAIL*) break;; esac; sleep 30; done
  echo "$(date +%H:%M) $label: FINAL $s"
  out=$SRC/output/$label; mkdir -p "$out"
  $K kernels output $R -p "$out" >/dev/null 2>&1
  python -c "import json;s=json.load(open('$out/summary.json'));print('  model',s['model'],'ok',s['requests_ok'],'failed',s['requests_failed'])" 2>&1 | tail -1
  case "$s" in *COMPLETE*) ;; *) echo "STOPPING: $label did not complete"; exit 1;; esac
done
echo "ALL DONE"
