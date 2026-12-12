# What a 10-minute snapshot loses, and what fits in the same space (opencost#4262)

For [opencost/opencost#4262](https://github.com/opencost/opencost/issues/4262), 12 Dec 2026. Script:
`tradeoff.py`. Outputs: `output/`. Reproduce from the repository root (needs Python 3 with numpy and pandas):

```
python sampling-4262/tradeoff.py sampling-4262/output \
  pipeline-long/output/v1 pipeline-long/output/v2 \
  --study study/output/v1 study/output/v2 study/output/v3 study/output/v4-3b
```

It runs in about 10 s on a laptop and needs no GPU. It only reads the 1 Hz traces already in this repository.

## Question

Issue #4262 says OpenCost keeps a snapshot every 10 minutes with aggregates such as avg and max, and that this loses
detail for bursty workloads. It asks for the most information per byte. This study takes real 1 Hz GPU traces,
cuts them into 10-minute buckets, stores each bucket in 14 ways, and measures what each one gets wrong and how many
bytes it costs.

## What OpenCost does today (read from the code, `develop` at d14ddb5c, 10 Dec)

- `modules/collector-source/pkg/collector/config.go`: resolutions 10m, 1h and 1d. The scrape interval is
  `COLLECTOR_SCRAPE_INTERVAL`, default `30s` (`pkg/env/collectorenv.go`).
- `pkg/collector/collector.go`: GPU usage is two `MetricCollector`s on `DCGM_FI_PROF_GR_ENGINE_ACTIVE` per
  container, one with `aggregator.AverageOverTime` and one with `aggregator.MaxOverTime`.
- `pkg/metric/aggregator/avgovertime.go`: the average is the total divided by the number of distinct scrape
  timestamps. So a 10-minute bucket averages about 20 scraped values.
- Each value is written as a float64 (`metric_codecs.go`, `WriteFloat64`). So avg+max costs 16 bytes per series
  per bucket, before labels.
- New aggregators would plug in through the `MetricAggregator` interface (`Update(value, timestamp, ...)`,
  `Value() []MetricValue`). This study does not test that.

## Data

| Source | Duration at 1 Hz | Load |
|---|---|---|
| `pipeline-long/output/v1`, `v2` | 2 x 125 min (7,499 + 7,500 s) | random Poisson traffic at sparse, moderate and heavy rates with idle gaps, then 20 min of 5 s on / 10 s off |
| `study/output/v1`..`v4-3b`, GPU 0 | 4 x about 16.5 min (3,962 s) | 90 s phases: idle, decode at 1 to 64 concurrent requests, prefill, bursty, GPT-2 training |

In total 18,961 s (5.3 h) of NVML utilization and power from one Tesla T4 serving Qwen2.5 with vLLM 0.35.0, on
Kaggle.

- **Buckets:** 10 minutes, aligned to the wall clock like OpenCost's, then shifted by 1 to 9 minutes for more
  samples. That gives 259 buckets, of which 26 do not overlap. A bucket needs at least 98% of its seconds.
- **Ground truth:** the 1 Hz series itself.
- **Shapes,** fixed before looking at the results:
  - idle: busy under 2% of seconds
  - steady: busy 95% or more
  - otherwise bursty, split by mean busy-run length into short (under 30 s) and long

  | Shape | Buckets |
  |---|---|
  | bursty-short | 131 |
  | bursty-long | 64 |
  | steady | 56 |
  | idle | 8 |

  All 29 study buckets are bursty-long, because that run used 90 s phases.
- **Busy** means NVML utilization above 0 in that second. About 98% of 1 s samples are exactly 0 or 1 (1.5% in v1
  and 2.1% in v2 are in between).

## Byte model

- Every stored number costs 2 bytes: uint16 fixed point (1/65535 for a fraction, 0.01 W for power, a plain integer
  for a count). The rounding error is under 0.0001 and is ignored.
- Variable-size encodings (DDSketch, run-length, delta+deflate) are really encoded, and their bytes are counted.
- Labels and timestamps are left out because they are the same for every encoding.
- OpenCost stores float64, so today's avg+max is **16 bytes in OpenCost** and **4 bytes in this model**.

## Encodings

| Encoding | Stores |
|---|---|
| today: avg+max of 30 s scrapes | avg and max of the 20 values seen at 30 s scrapes. Each scrape takes the 1 s value at that second, because the exporter's value is a point sample (checked in `pipeline/`). Errors are averaged over all 30 scrape phases. |
| today, if scrapes were 30 s means* | Same, but each scraped value is the mean of the last 30 s. That is how NVIDIA documents profiling fields such as GR_ENGINE_ACTIVE; **not measured here**. The small error left comes from buckets cut at their edges in this model. |
| avg+max of 1 s samples | Today's structure, but fed every second |
| avg + p50/p90/p95/p99 + max | 6 values |
| run stats | avg, max, idle seconds, number of busy runs, longest run, leading busy run, trailing busy run: 7 values. The mean run length is busy seconds divided by the number of runs. |
| histogram N bins + sum | Utilization: one bin for exactly 0, one for (0.99, 1], and equal bins between. Power: equal bins over 0 to 112 W (1.6 x the T4's 70 W limit). |
| DDSketch a | Log buckets with relative error a, plus a zero count and the sum. Bucket indexes and counts are varint encoded. |
| N s means | A downsampled series |
| full 1 Hz | Every sample, run-length encoded, or delta encoded and then deflated |

## Results

### GPU utilization, 10-minute buckets

| Encoding | Bytes | avg error, p95 (random) | avg error, p95 (periodic) | idle s error, p95 | burst count error (median, relative) | idle/steady/bursty correct | short vs long bursts correct |
|---|---|---|---|---|---|---|---|
| today: avg+max of 30 s scrapes | 4 | 0.110 | 0.641 | 240 | n/a | 88% | n/a |
| today, if scrapes were 30 s means* | 4 | 0.029 | 0.020 | 22 | n/a | 99% | n/a |
| avg+max of 1 s samples | 4 | 0.000 | 0.000 | 15 | n/a | 99% | n/a |
| avg + p50/p90/p95/p99 + max | 12 | 0.000 | 0.000 | 15 | n/a | 99% | n/a |
| run stats: avg, max, idle s, runs, longest, lead, trail | 14 | 0.000 | 0.000 | 0 | 0% | 100% | 100% |
| histogram 8 bins + sum | 18 | 0.000 | 0.000 | 0 | n/a | 100% | n/a |
| histogram 16 bins + sum | 34 | 0.000 | 0.000 | 0 | n/a | 100% | n/a |
| DDSketch a=0.05 | 20 (max 44) | 0.000 | 0.000 | 0 | n/a | 100% | n/a |
| DDSketch a=0.01 | 25 (max 65) | 0.000 | 0.000 | 0 | n/a | 100% | n/a |
| 120 s means (5 values) | 10 | 0.000 | 0.012 | 18 | 95% | 99% | 33% |
| 60 s means (10 values) | 20 | 0.000 | 0.007 | 17 | 95% | 99% | 33% |
| 30 s means (20 values) | 40 | 0.000 | 0.003 | 17 | 95% | 99% | 34% |
| full 1 Hz, run-length | 127 (max 417) | 0.000 | 0.000 | 0 | 0% | 100% | 100% |
| full 1 Hz, delta+deflate | 100 (max 284) | 0.000 | 0.000 | 0 | 0% | 100% | 100% |

### GPU power, 10-minute buckets (W)

| Encoding | Bytes | mean error, p95 | p50 error, median | p95 error, median | p95 error, p95 | max error, median |
|---|---|---|---|---|---|---|
| today: avg+max of 30 s scrapes | 4 | 14.27 | n/a | 1.51 | 33.20 | 10.27 |
| avg+max of 1 s samples | 4 | 0.00 | n/a | 11.77 | 29.68 | 0.00 |
| avg + p50/p90/p95/p99 + max | 12 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| histogram 8 bins + sum | 18 | 0.00 | 3.80 | 1.29 | 6.34 | n/a |
| histogram 16 bins + sum | 34 | 0.00 | 0.63 | 1.26 | 2.36 | n/a |
| DDSketch a=0.05 | 24 (max 38) | 0.00 | 1.64 | 1.94 | 3.30 | 1.44 |
| DDSketch a=0.01 | 64 (max 94) | 0.00 | 0.24 | 0.37 | 0.67 | 0.46 |
| 120 s means (5 values) | 10 | 0.06 | 2.50 | 5.52 | 21.00 | 19.67 |
| 60 s means (10 values) | 20 | 0.04 | 2.05 | 4.58 | 20.63 | 18.35 |
| 30 s means (20 values) | 40 | 0.01 | 1.96 | 4.46 | 20.42 | 17.69 |
| full 1 Hz, run-length | 1485 (max 1800) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| full 1 Hz, delta+deflate | 868 (max 1052) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### Rolling 10-minute buckets up to 1 hour (13 hourly buckets, 2 of them non-overlapping)

| What the hour is rebuilt from | Unit | error, median | error, max |
|---|---|---|---|
| power p95: keep the six 10-min p95s, take their max | W | 2.58 | 4.17 |
| power p95: keep the six 10-min p95s, take their mean | W | 0.39 | 6.08 |
| power p95: add six 16-bin histograms | W | 0.63 | 1.87 |
| power p95: merge six DDSketches (a=0.05) | W | 1.06 | 1.64 |
| power p95: merge six DDSketches (a=0.01) | W | 0.17 | 0.67 |
| util burst count: add six run counts | bursts | 3.00 | 5.00 |
| util burst count: merge with leading/trailing runs | bursts | 0.00 | 0.00 |
| util longest burst: max of six longest runs | s | 504.00 | 719.00 |
| util longest burst: merge with leading/trailing runs | s | 0.00 | 0.00 |
Errors are absolute. "p95" in a column title means the 95th percentile of that error over buckets.
"Random" means buckets with no periodic load (185 of them); "periodic" means buckets that are at least half periodic
load (36). Burst count and burst type are scored on bursty buckets only.

Here is how each encoding estimates idle seconds and burst type:
- Encodings with no zero count use 600 x (1 - avg), which assumes the signal is binary.
- Downsampled series count busy runs at their own resolution.

## Findings

1. **The collection rate costs more than the data structure.**
   - avg+max over 30 s scrapes is off by up to 0.11 (p95) on random traffic and 0.64 on the periodic load.
   - The same two numbers computed from 1 s samples are exact.
   - The real exporter → Prometheus → OpenCost pipeline gave 0.07 (v1) and 0.10 (v2) at 10-minute windows on the
     same random traffic (`pipeline-long/output/*/window_stats.csv`). That agrees with the simulation, which
     averages over all scrape phases.
   - If the field were a 30 s interval average, as NVIDIA documents for profiling fields, most of this error would go
     away. That was not measured.
2. **For GPU utilization, quantiles carry almost nothing.**
   - At 1 Hz the signal is nearly binary, so the true p95 of a bucket was exactly 0 or 1 in 99.6% of buckets.
   - avg + four quantiles + max (12 B) answers no more questions than avg+max (4 B).
3. **What avg+max loses is the burst shape.**
   - Take the long-run buckets with average utilization 0.3–0.6. 72 were many short bursts (median 35 runs of about 8 s), and 12
     were one or two long runs (median 166 s).
   - avg and max cannot tell these apart: max is 1.0 in both.
   - Run stats (7 values, 14 B in this model, less than today's 16 B in OpenCost) store idle seconds, run count and
     run lengths directly. So they are exact on those questions **by construction**. The useful result is that 14 B
     is enough.
   - A 60 s downsampled series (20 B) misses a median 95% of the bursts in a bucket. It calls nearly every bursty bucket "long bursts", so it
     gets the short/long split right only on the 33% of buckets that really are long.
4. **Mergeability matters because OpenCost rolls 10m buckets into 1h and 1d.**
   - Burst count and longest run do not add up across buckets: a run that crosses a bucket edge is counted twice and
     cut in two. The longest run was off by a median of 504 s at 1 h.
   - Keeping the leading and trailing busy-run lengths (4 more bytes) makes the merge exact. Run count and longest run
     had 0 error on all 13 hourly buckets.
   - The merge is associative, so it also works for 1h → 1d. It was checked on 3,000 random splits
     (`merge_runs` in `tradeoff.py`).
5. **For a continuous metric (power), quantiles are exact per bucket but do not merge.**
   - Rebuilding a 1 h p95 from the six 10-minute p95s was off by up to 4.2 W (taking their max) or 6.1 W (taking their
     mean).
   - A 16-bin histogram (34 B) or a DDSketch with a=0.05 (24 B median) merges by adding counts. Its 1 h p95 error was
     at most 1.9 W and 1.6 W.
   - The histogram needs a fixed range (here, anchored to the board power limit). DDSketch does not, but its size
     varies (up to 38 B).
6. **Keeping every 1 Hz sample costs far more than today.**
   - Utilization, delta+deflate: median 100 B per bucket, worst 284 B. That is 6–18x today's 16 B. It compresses well
     only because the signal is nearly binary, and bursty-short buckets are the most expensive (median 160 B).
   - Power: median 868 B (54x). Run-length encoding makes power larger than raw (1,485 B against 1,200 B raw), because
     the value changes almost every second.
   - So "everything at 1 Hz in today's space" is not possible for continuous metrics. Summaries chosen per metric type
     are.

## What this suggests (for discussion, not a design)

- **Near-binary activity signals** (NVML or DEV utilization): mergeable run stats, about 14 B, in place of avg+max.
  They answer "how many idle seconds", "how many bursts" and "how long".
- **Continuous signals** (power, memory, possibly GR_ENGINE_ACTIVE if it is a fractional interval average): a
  mergeable histogram or sketch, about 20–35 B, not stored quantiles.
- **Collecting every 1 s and summarizing locally** removes the scrape-phase error, but its CPU and network cost was
  not measured here.

## Limits

- **One GPU type** (T4), **one workload family** (vLLM LLM serving plus a little GPT-2 training), **one
  environment** (Kaggle).
- **NVML utilization, not `DCGM_FI_PROF_GR_ENGINE_ACTIVE`**, which OpenCost reads. Profiling is blocked on Kaggle
  (no CAP_SYS_ADMIN). If GR_ENGINE_ACTIVE is a fractional interval average, finding 2 may not hold for it.
- **The 1 Hz series is treated as the truth.** NVML utilization is itself sampled, so detail under 1 s is not
  covered.
- **259 buckets overlap.** Only 26 are independent, and only 13 hourly buckets (2 non-overlapping) were available for
  the rollup test. Results agree across the two long runs (seeds 4260/7 and 4261/8; see
  `output/util_summary_by_run.csv`).
- **The scored questions are partly circular.** Run stats store exactly what they are scored on. The point is
  which questions each encoding can answer at all, and at what size, not a ranking.
- **Byte counts leave out labels, timestamps and container overhead,** and assume 2-byte values. OpenCost currently
  uses 8-byte floats for everything.
- **The "today" rows are a simulation from 1 s data,** cross-checked against the real pipeline (finding 1).

## Files

| File | What |
|---|---|
| `tradeoff.py` | The whole study: loading, encodings, DDSketch, mergeable run summary, scoring, rollup |
| `output/util_summary.csv`, `power_summary.csv` | The tables above |
| `output/util_summary_by_run.csv` | The same per run |
| `output/util_per_snapshot.csv` | Every bucket x encoding, with errors |
| `output/rollup_1h.csv` | The hourly rollup test |
| `output/meta.json` | Counts, shape mix, rollup error summary |
| `output/tables.md` | The tables, generated from the CSVs |
