# How LLM inference and training load shows up in GPU activity metrics

An empirical study for [opencost/opencost#4260](https://github.com/opencost/opencost/issues/4260) (GPU busy and idle
behaviour detection), plus a storage tradeoff study for
[#4262](https://github.com/opencost/opencost/issues/4262) (high-frequency sampling) built on the same traces.
OpenCost reports GPU usage from `DCGM_FI_PROF_GR_ENGINE_ACTIVE`, using `avg_over_time` and `max_over_time` over a
window. These notebooks put controlled light and heavy vLLM inference and
training load on a GPU. They record what the activity metrics show next to the work actually done, then run
OpenCost's own queries over the result.

**Limitation:** every run here is on Kaggle (2x Tesla T4). Kaggle does not grant `CAP_SYS_ADMIN`, so DCGM's
profiling fields, including GR_ENGINE_ACTIVE, fail with error -29. The activity signal is therefore NVML
utilization (what `nvidia-smi` shows) and `DCGM_FI_DEV_GPU_UTIL_RATIO`, **not** GR_ENGINE_ACTIVE. The notebooks read
the DCGM profiling fields automatically on a machine that allows them.

## Results so far

The full tables are in the findings files below.

From [`study/output/FINDINGS-ALL.md`](study/output/FINDINGS-ALL.md): 4 runs, 4,925 requests, 0 failed.

| Run | Utilization, 1 to 64 concurrent | Generated tok/s, 1 concurrent | Generated tok/s, 64 concurrent |
|---|---|---|---|
| v1 (Qwen2.5-1.5B) | 0.98-1.00 | 64 | 1,681 |
| v2 (1.5B) | 0.98-1.00 | 63 | 1,640 |
| v3 (1.5B) | 0.99-1.00 | 51 | 1,574 |
| v4 (Qwen2.5-3B) | 0.99-1.00 | 23 | 963 |

- **Concurrency:** utilization stays flat while throughput grows 26-42x.
- **Prefill-heavy load:** reads 0.99-1.00 at 8-13 generated tok/s, while processing 1,666-2,636 prompt tok/s.
- **Power cap:** every busy second carried NVML clock-event reason 0x4 (software power cap, 61-68 W of 70 W).
- **Hidden slowdown:** at 1 concurrent request, v3 made 20% fewer tok/s than v1 at the same utilization, with a
  lower SM clock.
- **Training, batch 4 to batch 16:** about 7 points more utilization and 19-24% more throughput.

From [`pipeline/output/v1/FINDINGS.md`](pipeline/output/v1/FINDINGS.md). This run used dcgm-exporter 4.10.0 at its
default 30 s interval and Prometheus scraping every 15 s, then OpenCost's queries on `DCGM_FI_DEV_GPU_UTIL_RATIO`:

| Phase (2-3 min) | True mean (NVML, 1 s) | OpenCost avg | OpenCost max |
|---|---|---|---|
| 64 concurrent decode | 0.99 | 0.75 | 1.0 |
| Prefill-heavy | 1.00 | 0.78 | 1.0 |
| Bursty, 5 s on / 10 s off | 0.40 | 0.125 | 1.0 |
| Idle right after load | 0.00 | 0.125 | 1.0 |

- **Point samples:** every exported value was exactly 0 or 1, so this device field is a point sample taken every
  30 s.
- **Aliasing:** in the bursty phase, the 15 s load cycle divides the 30 s refresh, so every sample hits the same part
  of the cycle.
- **Short windows:** these windows are 2-3 min. The long-window run below tests longer ones.
- **No data at all:** with its default counters, dcgm-exporter exits when profiling is blocked (known upstream:
  NVIDIA/dcgm-exporter#407). So such a cluster gives OpenCost no GPU data.

From [`pipeline-long/output/v1/FINDINGS.md`](pipeline-long/output/v1/FINDINGS.md) and
[`v2/FINDINGS.md`](pipeline-long/output/v2/FINDINGS.md): the same stack for 125 minutes, run twice with different
seeds. Each run had 100 min of random traffic (a seeded mix of idle, sparse and saturating segments, with open-loop
Poisson arrivals), then 20 min of 5 s on / 10 s off. Together that was 28,062 requests, 0 failed. OpenCost's avg
query was evaluated every 60 s for each window length:

| Window | Random traffic: 95th pct abs error (v1 / v2) | Random: bias (v1 / v2) |
|---|---|---|
| 2 min | 0.267 / 0.329 | +0.019 / +0.017 |
| 10 min | 0.071 / 0.100 | +0.019 / +0.011 |
| 60 min | 0.028 / 0.019 | +0.020 / +0.007 |
| whole random part (100 min) | 0.019 / 0.017 | +0.019 / +0.017 |

| Periodic part (5 s on / 10 s off, 20 min) | True mean | OpenCost avg | Refreshes reading 0 |
|---|---|---|---|
| v1 | 0.39 | 0.005-0.025 | 39 of 40 |
| v2 | 0.36 | 1.000 | 0 of 40 |

- **Random traffic:** the error shrinks with window length in both runs. Quantization and staleness average out.
- **Small bias:** a positive bias remains, nearly all from sparse load. Pooled over both runs it is +0.054 in sparse
  segments, with a standard error of 0.049, so it is not established
  ([`pipeline-long/dev/sparse_bias.py`](pipeline-long/dev/sparse_bias.py)).
- **Periodic traffic:** a longer window does not help, and the sign is luck. The same load read 2.5% in one run and
  100% in the other, depending only on how the 15 s load cycle lined up with the 30 s refresh.
- **Max:** in random traffic, `max_over_time` was 1.0 in every window of 30 min or more.

A result from the first run, that 30 s point samples miss bursts, was **withdrawn**. NVIDIA documents profiling
values as interval averages (see [`DCGM-NOTES.md`](DCGM-NOTES.md)).

**Not yet measured:** GR_ENGINE_ACTIVE, SM activity, occupancy, tensor and DRAM activity. These need a GPU where
DCGM profiling is allowed.

## Storage tradeoff for 10-minute snapshots (opencost/opencost#4262)

[`sampling-4262/RESULTS.md`](sampling-4262/RESULTS.md) reuses the 1 Hz traces above (5.3 h in total). It cuts them
into 10-minute buckets like OpenCost's collector, stores each bucket in 14 ways, and scores each way against the full
1 Hz series. Every value is counted at 2 bytes, so today's avg+max is 4 B here (16 B as OpenCost's float64s).

| Stored per 10-minute bucket | Bytes | What it gets right or wrong |
|---|---|---|
| avg+max of 30 s scrapes (today) | 4 | avg off by up to 0.11 (p95) on random traffic, 0.64 on periodic load |
| avg+max of 1 s samples | 4 | avg exact; says nothing about burst count or length |
| 7 run statistics (avg, max, idle s, run count, longest, leading/trailing run) | 14 | idle time and bursts kept; merges exactly into 1 h and 1 d |
| 60 s downsampled series | 20 | misses a median 95% of bursts |
| 16-bin histogram / DDSketch (power) | 34 / about 24 | 1 h p95 within 2 W after merging; stored p95s were up to 4-6 W off |
| every 1 Hz sample, delta+deflate | about 100 (util), about 870 (power) | exact, at 6-54x today's 16 B |

- **Utilization quantiles:** at 1 Hz, utilization is almost binary, so a bucket's p95 was exactly 0 or 1 in 99.6% of
  buckets. Quantiles add little for it.
- **Limits:** the same as above (NVML utilization, one GPU type, one workload family). The cost of collecting every
  second was not measured.

## What is here

| Path | What it is |
|---|---|
| `feasibility/feasibility.ipynb` | 10-minute check: can this machine read DCGM profiling fields, and does vLLM run? |
| `study/gpu_activity_study.ipynb` | The main study (phases listed below). |
| `study/output/v1`, `v2`, `v3`, `v4-3b` | Raw per-second samples (CSV), per-request timings, summaries, plots and logs of each run. |
| `study/output/v1/reanalysis` | Run v1 re-analysed with the corrected analysis cells (now in the notebook). |
| `pipeline/pipeline.ipynb` | dcgm-exporter + Prometheus + OpenCost's queries under the same kind of load. |
| `pipeline/output/v1` | Results of the pipeline run. |
| `pipeline-long/pipeline_long.ipynb` | The same pipeline for 125 min of random and periodic traffic, with OpenCost's queries over windows of 2 min to 100 min. |
| `pipeline-long/output/v1`, `v2` | Results of the two long runs (seeds 4260/7 and 4261/8): per-window errors (`windows.csv`, `window_stats.csv`), per-request timings, logs. |
| `sampling-4262/tradeoff.py`, `RESULTS.md`, `output/` | The storage tradeoff study for #4262: one script, no GPU, about 10 s. |
| `DCGM-NOTES.md` | What NVIDIA's documentation says, with links. |
| `study/dev/`, `pipeline/dev/`, `pipeline-long/dev/` | Helpers: dry runs on synthetic data (no GPU), re-analysis, run comparison, the sparse-load bias check, a script that runs the series on Kaggle. |

**Study phases**, 90 s each, on GPU 0 (GPU 1 stays idle as a control):

| Phase | Load |
|---|---|
| Idle | model loaded, no requests |
| Decode | 1, 4, 16 and 64 concurrent requests, 64-token prompts and 256 output tokens |
| Prefill | 16 concurrent requests, about 1,550-token prompts and 8 output tokens |
| Bursty | 5 s on, 10 s off |
| Idle again | model loaded, no requests |
| Training | GPT-2 at sequence length 512, batch 4 and batch 16 |

Sampled every second:
- NVML utilization, SM clock, power and clock-event reasons
- DCGM fields 1001-1005 and 203, when readable
- vLLM's `/metrics`: running and waiting requests, KV cache use, prompt and generated token counters

## Reproduce

1. Install the Kaggle CLI and sign in: `pip install kaggle`, then `kaggle auth login`.
2. In `study/kernel-metadata.json`, replace `YOUR_KAGGLE_USERNAME` with your Kaggle username.
3. Run `kaggle kernels push -p study --accelerator NvidiaTeslaT4`. Use the T4, because the P100 has no DCGM
   profiling fields. The same works for `feasibility/`, `pipeline/` and
   `pipeline-long/` (about 2 h 15 min; set `SCHEDULE_SEED` and `REQUEST_SEED` at the top of the notebook).
4. When the run finishes, download the results with `kaggle kernels output YOUR_KAGGLE_USERNAME/opencost-gpu-activity-study -p out`.

Other entry points:
- **Repeat series:** `KAGGLE_KERNEL=you/opencost-gpu-activity-study study/dev/run_series.sh v2:Qwen/Qwen2.5-1.5B-Instruct`
- **Compare runs:** `python study/dev/compare_runs.py study/output v1 v2 v3 v4-3b`
- **Storage tradeoff study (#4262), no GPU:** `python sampling-4262/tradeoff.py sampling-4262/output pipeline-long/output/v1 pipeline-long/output/v2 --study study/output/v1 study/output/v2 study/output/v3 study/output/v4-3b`
- **Dry run on synthetic data, no GPU:** `python study/dev/dryrun_analysis.py study/gpu_activity_study.ipynb out_dry`

The notebooks were only run on Kaggle. They install DCGM with apt, so they should also work on another Ubuntu machine
with an NVIDIA GPU, but that is untested. Where DCGM profiling is allowed (bare metal with admin rights, or a container
with `SYS_ADMIN`), they use GR_ENGINE_ACTIVE and the other profiling fields instead of NVML.

## AI assistance

I used AI tools (Claude Code) to help write the notebooks, analysis scripts and these notes. I ran every experiment
and checked the results; the numbers come from the data in this repository.

## License

Apache License 2.0, see [LICENSE](LICENSE).
