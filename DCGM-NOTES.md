# DCGM and dcgm-exporter: what the docs say (checked 11 Dec 2026)

1. **Profiling values are interval averages.** GR engine (field 1001):
   - Definition: "The fraction of time any portion of the graphics or compute engines were active."
   - "The value represents an average over a time interval and is not an instantaneous value."
   - SM activity (1002) carries the same sentence.
   - Source: https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html (Profiling Metrics)
2. **Sampling.**
   - "By default, DCGM provides the metrics at a sample rate of 1Hz (every 1000ms) ... (minimum is 100ms)".
   - Multiplexing: "collection at higher frequencies will result in zeroes returned".
   - Source: same page.
3. **dcgm-exporter.**
   - `-c, --collect-interval`, default 30000 ms: "sets the default DCGM watch cadence requested by the exporter".
   - "Each HTTP scrape reads the latest cached sample".
   - NOT CONFIRMED: whether the averaging window of an exported profiling value equals that 30 s cadence.
     Measure it: under bursty load, compare `dcgmi dmon -d 30000` with `-d 1000` on a GPU where profiling is allowed.
   - Sources: https://docs.nvidia.com/datacenter/dcgm/latest/reference/command-line-reference/dcgm-exporter.html and
     https://docs.nvidia.com/datacenter/dcgm/latest/installation/install-dcgm-exporter.html
4. **Privileges.**
   - "Profiling of the GPU counters requires administrator privileges".
   - "ensure that nv-hostengine is started with superuser privileges".
   - In containers, profiling needs SYS_ADMIN (the exporter's Docker example uses `--cap-add SYS_ADMIN`).
   - This fits Kaggle's error -29: root, but without the capability.
   - On a shared cluster as a normal user, profiling probably fails too, unless an admin runs the host engine or
     exporter.
5. **Metric rename.**
   - dcgm-exporter 4.9.0 (6 Nov 2026) renamed DCGM_FI_PROF_GR_ENGINE_ACTIVE to DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO
     (and DEC_UTIL to DEC_UTIL_RATIO). OpenCost reads only the old names.
   - Already being fixed by opencost/opencost PR #4282 (Ismael-Sallami, opened 7 Dec).
6. **Not in the docs:** how GR_ENGINE_ACTIVE relates to NVML / nvidia-smi utilization. Our Kaggle numbers use
   NVML, so say "NVML utilization", never "GR_ENGINE_ACTIVE".

Effect on the study:
- The "30 s point sample misses bursts" result (v1 finding 6) assumed point samples, so it is withdrawn.
- If exported values average over the watch interval, then OpenCost's `max_over_time` returns the largest
  30 s average, not the peak: short spikes are flattened. This is plausible but unmeasured.
