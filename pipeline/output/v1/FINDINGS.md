# Pipeline run v1: Kaggle 2x T4, 11 Dec 2026 (pipeline/pipeline.ipynb)

Setup:
- dcgm-exporter 4.10.0 (apt package datacenter-gpu-manager-exporter), embedded DCGM 4.8.0-2, Prometheus v3.17.0
  scraping every 15 s, exporter at its default collect interval.
- vLLM 0.35.0 with Qwen2.5-1.5B-Instruct on GPU 0; 2,140 requests, 0 failed.
- Metric: DCGM_FI_DEV_GPU_UTIL_RATIO, because profiling fields are blocked on Kaggle.
- uid 0, but CapEff 0xa80425fb: no CAP_SYS_ADMIN (bit 21).

1. **The exporter exits with its own default metric list when profiling is blocked.**
   - With default-counters.csv, which includes the DCGM_FI_PROF_* lines, dcgm-exporter 4.10.0 exited with code 1.
   - Error: "error watching fields: Host engine is running as non-root" ... "DCGM collector for entity type 'GPU'
     cannot be initialized" (exporter_defaults.log).
   - So no GPU metrics were exported at all. With the PROF lines removed it started normally.
   - Known upstream behaviour: dcgm-exporter #407 and #402 (closed; NVIDIA says the requirement is inherited from
     DCGM).
2. **DCGM_FI_DEV_GPU_UTIL_RATIO at the default interval is a point sample.**
   - 30 refreshes, all exactly 30 s apart.
   - Every exported value was exactly 0 or 1.
   - Compared with NVML at that second, the error was 0.000. Compared with the NVML mean over the previous 30 s,
     it was 0.252.
   - This is the device-utilization field. NVIDIA documents profiling fields (GR_ENGINE_ACTIVE) as interval averages.
     They were not tested here.
3. **OpenCost's queries over each phase** (avg/max_over_time over the phase window, evaluated at its end):

   | phase | true mean (NVML 1 s) | OpenCost avg | OpenCost max |
   |---|---|---|---|
   | idle_server | 0.000 | 0.000 | 0.0 |
   | c1_decode | 0.987 | 0.875 | 1.0 |
   | c64_decode | 0.992 | 0.750 | 1.0 |
   | bursty 5 s on / 10 s off | 0.397 | 0.125 | 1.0 |
   | bursty 20 s on / 40 s off | 0.339 | 0.500 | 1.0 |
   | c16_prefill | 1.000 | 0.778 | 1.0 |
   | idle_after | 0.000 | 0.125 | 1.0 |

   - **Quantization.** A 2-minute window holds only 4 exported values, so the average moves in steps of 1/8.
     One refresh landing in the 10 s gap between phases holds 0 for 30 s, which turns a 0.99-busy phase into 0.75.
   - **Aliasing.** The 5-on/10-off load repeats every 15 s, which divides the 30 s refresh period, so every refresh
     hit the same part of the cycle: 0.125 against a true 0.397. This error does not shrink with a longer window
     while the load stays periodic. Real traffic is rarely this regular.
   - **Staleness.** The GPU was idle for the whole idle_after phase, yet max reported 1.0 and avg 0.125. The last
     busy value was carried for up to 30 s into the window.
   - **Max says nothing:** 1.0 in every phase that had, or followed, any load.

Limits:
- Device-utilization field, not GR_ENGINE_ACTIVE.
- Windows of 2-3 min. OpenCost usually queries hours or days, where quantization and staleness matter less for steady
  load.
- One run.
