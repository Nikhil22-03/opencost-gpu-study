# Run v1: Kaggle 2x T4, 11 Dec 2026 (study notebook, first version)

Setup:
- Qwen2.5-1.5B-Instruct, fp16, vLLM 0.35.0 on GPU 0; GPU 1 idle as a control.
- Phases of 90 s each; 1,391 requests, 0 failed.
- Activity signal is NVML util_gpu, because DCGM profiling fields fail on Kaggle with error -29.
- Numbers come from `reanalysis/`, which has the three analysis fixes (30 s alignments, training-token spreading, prompt tokens).

| phase | util mean | generated tok/s | prompt tok/s | SM clock MHz (max 1590) | power W (limit 70) |
|---|---|---|---|---|---|
| idle_server | 0.000 | 0 | 0 | 585 | 26.5 |
| c1_decode | 0.977 | 64 | 20 | 964 | 67.0 |
| c4_decode | 0.998 | 245 | 78 | 1130 | 67.6 |
| c16_decode | 0.989 | 785 | 251 | 1084 | 67.0 |
| c64_decode | 0.990 | 1681 | 534 | 1110 | 67.1 |
| c16_prefill | 1.000 | 13 | 2636 | 1339 | 66.2 |
| bursty_c16 (5 s on / 10 s off) | 0.349 | 273 | 173 | 828 | 45.1 |
| idle_after | 0.000 | 0 | 0 | 585 | 29.5 |
| train_bs4 (GPT-2, seq 512) | 0.926 | trained 8,350 | | 982 | 63.2 |
| train_bs16 | 0.993 | trained 10,353 | | 959 | 67.3 |

Observations, for this setup only:
1. Utilization reads 98-100% from 1 to 64 concurrent requests, while generated tokens/s rise 26x (64 to 1,681).
   Utilization says whether a kernel ran, not how much of the GPU's capacity was used.
   This matches the claim in #3915, here measured with NVML rather than DCGM.
2. Power gives no extra signal either: about 67 W in every busy phase. The NVML clock-event reason was 0x4
   (software power cap) in almost every busy second, so the T4 ran power-capped at 960-1340 MHz of its 1590 MHz.
3. The prefill phase reads 100% utilization with 13 generated tok/s and 2,636 prompt tok/s.
   A generated-tokens metric alone would call that GPU nearly idle.
4. Training: batch 4 reads 0.93 and batch 16 reads 0.99, a 7% difference, while throughput differs by 24%.
5. Idle with the model loaded reads 0.000 at 26.5 W. The idle control GPU read 0 throughout.
   So "server up, no traffic" is easy to detect; "busy but underused" is not.
6. WITHDRAWN (11 Dec): the bursty / 30 s point-sample result. The DCGM docs say profiling values are
   "an average over a time interval and ... not an instantaneous value" (see ../../../DCGM-NOTES.md).

Limits:
- NVML util_gpu is not DCGM_FI_PROF_GR_ENGINE_ACTIVE.
- One GPU type, which is power-capped. One small model. One run, with no repeats.
