# Four runs on Kaggle 2x T4, 11 Dec 2026

Runs:
- v1, v2 and v3 use Qwen2.5-1.5B-Instruct; v4-3b uses Qwen2.5-3B-Instruct. All on vLLM 0.35.0, fp16, phases of 90 s.
- Requests OK / failed: 1391/0, 1388/0, 1295/0, 851/0.
- Activity signal: NVML util_gpu (DCGM profiling is blocked on Kaggle); this is not DCGM_FI_PROF_GR_ENGINE_ACTIVE.
- Tables: `python dev/compare_runs.py output v1 v2 v3 v4-3b`.

What held in all four runs:
1. **Utilization is flat while work changes a lot.**
   - Utilization was 0.98-1.00 at every concurrency from 1 to 64.
   - Generated tokens/s from 1 to 64 concurrent requests:

     | run | 1 request | 64 requests | ratio |
     |---|---|---|---|
     | v1 (1.5B) | 64 | 1,681 | 26x |
     | v2 (1.5B) | 63 | 1,640 | 26x |
     | v3 (1.5B) | 51 | 1,574 | 31x |
     | v4-3b (3B) | 23 | 963 | 42x |

2. **The same utilization hides machine-to-machine differences.**
   - At 1 concurrent request, v3 made 20% fewer tokens/s than v1 (51 vs 64) at the same utilization (0.986 vs 0.977).
   - Its SM clock was 631 MHz against v1's 964.
   - Every busy second in every run had NVML clock-event reason 0x4 (software power cap). Busy power was 61-68 W against the 70 W limit.
3. **Model size is invisible.** The 3B model made roughly half the tokens/s of the 1.5B model at identical utilization.
4. **Prefill:**
   - 0.99-1.00 utilization at 8-13 generated tok/s.
   - Prompt throughput was 1,666-2,636 tok/s.
5. **Training:**
   - batch 4 utilization was 0.917-0.930, batch 16 was 0.987-0.997, so about 7 points apart.
   - Training throughput was 19-24% higher at batch 16 in every run.
6. **Idle is clear.**
   - With the model loaded and no traffic, utilization read 0.000 at 26-34 W.
   - The idle control GPU read 0 in every run.
7. **Bursty (5 s on, 10 s off):**
   - 1.5B: 0.35-0.38; 3B: 0.63.
   - The 3B model's requests keep running after the 5 s window closes, so busy time grows past the duty cycle.
   - The phase controls when requests start, not how long the GPU works.

Withdrawn: the 30 s point-sample result from v1 (see ../../DCGM-NOTES.md).

Limits:
- NVML utilization, not DCGM GR_ENGINE_ACTIVE.
- One GPU type, power-capped at 70 W.
- Small models.
- Three repeats at 1.5B and one at 3B.
- Kaggle may assign different physical GPUs on each run; that is likely the source of the clock differences.
