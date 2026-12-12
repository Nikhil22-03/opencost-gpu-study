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
