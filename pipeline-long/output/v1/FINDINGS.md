# Long-window run v1: Kaggle 2x T4, 12 Dec 2026 (pipeline-long/pipeline_long.ipynb)

Question: OpenCost queries GPU usage over long windows (hours or days). Do the short-window errors from
`pipeline/output/v1` (quantization, aliasing, staleness) go away when the window is longer?

Setup (same stack as the pipeline run):
- dcgm-exporter 4.10.0 (apt), embedded DCGM 4.8.0-2, Prometheus v3.17.0 scraping every 15 s, exporter at its
  default collect interval.
- vLLM 0.35.0 with Qwen2.5-1.5B-Instruct on GPU 0.
- Metric: DCGM_FI_DEV_GPU_UTIL_RATIO. Profiling fields are blocked on Kaggle: uid 0, but CapEff 0xa80425fb has no
  CAP_SYS_ADMIN.
- Truth: NVML utilization read every second.
- 125 minutes in total:
  - 2 min idle
  - 100 min of random traffic: 18 segments of 2.5-9.5 min each, regime drawn per segment (idle, sparse
    0.05-0.3 req/s, moderate 0.5-3 req/s, heavy 4-12 req/s). Open-loop Poisson arrivals; prompts of 64, 256 or
    1024 tokens; max_tokens 16-512, log-uniform. Seeded, so the schedule repeats.
  - 20 min of 5 s on / 10 s off (16 concurrent requests, 64/64 tokens)
  - 3 min idle
- 14,875 requests, 0 failed. 2,964 arrivals were dropped by the in-flight cap of 96, almost all in heavy segments.
  The GPU was already at 100% there, so the drops do not change any activity number.
- OpenCost's query `avg(avg_over_time(M[W]))` (and max) was evaluated every 60 s for each window length W, and
  compared with the NVML mean over the same W.

1. **For random traffic, the average error shrinks with window length.**

   | window | windows | bias | mean abs error | 95th pct abs error | max abs error | max query = 1.0 |
   |---|---|---|---|---|---|---|
   | 2 min | 99 | +0.019 | 0.046 | 0.267 | 0.516 | 81% |
   | 5 min | 96 | +0.019 | 0.030 | 0.123 | 0.207 | 96% |
   | 10 min | 91 | +0.019 | 0.024 | 0.071 | 0.107 | 100% |
   | 30 min | 71 | +0.020 | 0.020 | 0.046 | 0.059 | 100% |
   | 60 min | 41 | +0.020 | 0.020 | 0.028 | 0.029 | 100% |
   | 100 min | 1 | +0.019 | 0.019 | 0.019 | 0.019 | 100% |

   - The spread (95th percentile) falls about 10x from 2 min to 60 min. Quantization and staleness average out.
   - A small bias of about +0.02 remains at every length. Nearly all of it comes from the four sparse segments
     (exported mean 0.366 against a true 0.309 over 51 refreshes, from `dev/sparse_bias.py`) and from busy-to-idle edges.
   - It is not smoothing inside DCGM: 49 of 51 exported values in sparse segments equal the NVML reading at the
     same second.
   - With 51 point samples of a load that is busy about 30% of the time, the standard error is about 0.065, so this
     is within chance.
   - **Second seed:** see [v2](../v2/FINDINGS.md). Pooled over both runs, the sparse difference is +0.054
     (standard error 0.049, z 1.1), so it is not established.
2. **For periodic traffic, a longer window does not help.**

   | window | windows | true mean | OpenCost avg | bias | max query = 1.0 |
   |---|---|---|---|---|---|
   | 2 min | 19 | 0.390 | 0.013 | -0.377 | 5% |
   | 5 min | 16 | 0.388 | 0.006 | -0.382 | 6% |
   | 10 min | 11 | 0.387 | 0.005 | -0.383 | 9% |
   | 20 min | 1 | 0.394 | 0.025 | -0.369 | 100% |

   - 39 of the 40 refreshes in the 20 minutes read 0. The 15 s cycle divides the 30 s refresh period, so every
     refresh lands on the same part of the cycle. That holds for any window length.
   - In [v2](../v2/FINDINGS.md), the same load had all 40 refreshes land in the busy part: OpenCost 1.0 against a
     true 0.36.
   - The GPU was busy about 39% of the time, and OpenCost would report 0.5-2.5%. If the refreshes had landed in
     the busy part, it would report about 100%.
   - Even the max query missed it: in 10-minute windows it was 1.0 in only 1 of 11, although the GPU hit 100% every
     15 s.
3. **Over the whole 125 minutes** OpenCost's average was 0.507 against a true 0.550 (-0.044). Almost all of that is
   the 20-minute periodic part.
4. **In the random part, the max query was 1.0 for every window of 10 minutes or more.** So `GPUUsageMax` says only
   "the GPU was used at some point". In the periodic part it was mostly 0 (point 2).
5. **Repeats of the pipeline run:**
   - The exported value is a point sample. All 41 value changes sit on a 30 s grid; error against NVML at that
     second is 0.013, and against the NVML 30 s mean it is 0.159.
   - dcgm-exporter 4.10.0 exits with code 1 on its default counters when profiling is blocked.

Per-segment numbers (opencost_queries.csv):
- Saturated segments (every moderate and heavy one, true mean 0.99-1.0): OpenCost avg 1.0.
- Idle segments: +0.044 and +0.024 right after saturated ones (the stale last busy value), 0.000 and -0.021 after
  sparse ones.
- Sparse segments: +0.02 to +0.13, each from 7-16 refreshes.

Limits:
- Device-utilization field, not GR_ENGINE_ACTIVE. Profiling fields report interval averages and may not alias the
  same way. That needs a machine with SYS_ADMIN.
- Every open-loop rate above about 1.5 req/s saturated the T4 with this model, so "moderate" and "heavy" both meant
  100% busy. The random part is mostly busy/idle with some sparse load, and has little steady mid-level load.
- One run, one seed, one GPU type. Longest window 100 min; OpenCost's default is often 24 h.
- 5 s on / 10 s off is the worst case for a 30 s refresh. Real periodic jobs (batch inference, polling) would need
  their period to share a factor with 30 s to alias this badly, but some will.
