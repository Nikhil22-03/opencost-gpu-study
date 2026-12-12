# Long-window run v2 (second seed): Kaggle 2x T4, 12 Dec 2026 (pipeline-long/pipeline_long.ipynb)

Same notebook, stack and design as [v1](../v1/FINDINGS.md); only the seeds differ:
- schedule seed 4261 (v1: 4260)
- request seed 8 (v1: 7)

4261 is simply the next seed. It was not picked by outcome.

Purpose: v1 left a small positive bias (about +0.02) in the random part, mostly from sparse segments. Is it real,
or was it noise?

Run:
- 19 segments: 2 min idle, then 100 min random (16 segments), 20 min of 5 s on / 10 s off, 3 min idle.
- 13,187 requests, 0 failed.
- 3,983 arrivals were dropped by the in-flight cap of 96, almost all in heavy segments where the GPU was already at
  100%.
- This schedule had one moderate segment at 0.7 req/s, which gave a true mean of 0.90: some mid-level load, which
  v1 lacked.

## 1. Random traffic: error shrinks with window length again

| window | v1 bias | v1 p95 abs error | v2 bias | v2 p95 abs error | v2 max query = 1.0 |
|---|---|---|---|---|---|
| 2 min | +0.019 | 0.267 | +0.017 | 0.329 | 77% |
| 5 min | +0.019 | 0.123 | +0.017 | 0.158 | 83% |
| 10 min | +0.019 | 0.071 | +0.011 | 0.100 | 89% |
| 30 min | +0.020 | 0.046 | +0.008 | 0.030 | 100% |
| 60 min | +0.020 | 0.028 | +0.007 | 0.019 | 100% |
| 100 min | +0.019 | 0.019 | +0.017 | 0.017 | 100% |

- Both seeds agree: the 95th-percentile error falls 10x (v1) and 17x (v2) from 2 min to 60 min.
- The max query was 1.0 for every random-traffic window of 30 min or more in both runs (v1: from 10 min).

## 2. The small positive bias: not established

From `dev/sparse_bias.py ../output/v1 ../output/v2`. Exported values are compared with the NVML 1 s mean over the
same sparse segments:

| | refreshes | exported mean | true mean | difference | standard error | z |
|---|---|---|---|---|---|---|
| v1 sparse | 51 | 0.366 | 0.309 | +0.057 | 0.065 | +0.88 |
| v2 sparse | 47 | 0.498 | 0.446 | +0.052 | 0.073 | +0.71 |
| pooled | 98 | 0.429 | 0.375 | +0.054 | 0.049 | +1.11 |

- Sparse segments again carry nearly all of the random-part bias: +0.015 of +0.017 (v1: +0.017 of +0.019).
- By sample count it is within noise (z 1.1, about p = 0.27). But 7 of the 8 sparse segments overestimate (sign test,
  two-sided p about 0.07). So it is not shown to be real, and not shown to be zero.
- No mechanism was found:
  - The exported value is a reading of the same counter within about a second of the 30 s grid.
  - The best match with NVML is at 0 s offset in v1 and -1 s in v2.
  - In sparse segments the exporter exported fractions (0.11, 0.24, 0.38, 0.45), not only 0 and 1, so it is not
    smoothed or thresholded.
  - The 30 s grid does not depend on the Poisson arrivals, so point samples should be unbiased.
- A sparse-only run (about 200 refreshes, standard error about 0.03) would settle it. Until then, report it as
  "about +0.05 in sparse load, not significant".

## 3. Periodic traffic: the aliasing error flipped sign

| run | refreshes reading 0 | true mean | OpenCost avg (2-20 min windows) | bias |
|---|---|---|---|---|
| v1 | 39 of 40 | 0.39 | 0.005-0.025 | -0.37 to -0.38 |
| v2 | 0 of 40 | 0.36 | 1.000 | +0.64 |

- The workload was identical. Only the phase between the 15 s load cycle and the 30 s refresh changed, and that
  phase is set by when the segment happened to start.
- So for a load whose period divides 30 s, OpenCost's average can land anywhere from about 0 to 1, and stays there
  at every window length.
- Over the whole 125 min, OpenCost read 0.666 against a true 0.549 (+0.116). In v1 it was -0.044.

## 4. Repeats

- The exported value is a point sample. All value changes sit on a 30 s grid. Error against NVML at that second is
  0.030; against the NVML 30 s mean it is 0.214.
- dcgm-exporter 4.10.0 exits with code 1 on its default counters when profiling is blocked.

## Limits

Same as v1:
- device-utilization field, not GR_ENGINE_ACTIVE
- longest window 100 min
- one GPU type

Two seeds are enough for the aliasing result (it flipped) but not for the small bias.
