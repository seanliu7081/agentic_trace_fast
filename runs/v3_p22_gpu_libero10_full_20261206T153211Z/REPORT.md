# v3_p22_gpu · LIBERO10-Collision

**80/100 estimated collision-free successes (80%)** under [scene-contact-v3, revision `337099c`](https://github.com/seanliu7081/Libero10-Collision/blob/337099c362ae88a94a0eca9155f03ecf3b65a4d4/docs/EVALUATION.md). These 80 episodes averaged **200.1 seconds** of execution and **12.31 model queries**.

[Suite metrics](results.json) · [Episode scores](episodes.csv) · [Policy source](https://github.com/seanliu7081/agentic_trace_fast/tree/40121bdeb37e38ff9d094c42c2fecf109b18741e)

## Results by task

| Task | Estimated successes | Rate | Mean execution (s) | Mean queries |
|---|---:|---:|---:|---:|
| T00 | 10/10 | 100% | 167.3 | 10.20 |
| T01 | 8/10 | 80% | 168.0 | 9.50 |
| T02 | 7/10 | 70% | 299.3 | 19.86 |
| T03 | 7/10 | 70% | 217.3 | 13.57 |
| T04 | 8/10 | 80% | 226.8 | 13.12 |
| T05 | 9/10 | 90% | 138.4 | 8.67 |
| T06 | 9/10 | 90% | 159.9 | 10.67 |
| T07 | 10/10 | 100% | 179.9 | 12.00 |
| T08 | 9/10 | 90% | 185.1 | 11.00 |
| T09 | 3/10 | 30% | 469.0 | 25.00 |
| **All tasks** | **80/100** | **80%** | **200.1** | **12.31** |

## Scoring

A success requires a LIBERO goal and zero forbidden scene collisions through the end of the recorded episode, including retreat and settling. Of the 100 episodes, 90 reached a goal at least once. The offline review counted 10 of those 90 as having a collision. The benchmark's `summarize_suite` function averages time and queries over the 80 estimated successes.

The review applied the revised force thresholds, five-substep persistence rule, motion limits and permitted cavity contacts to archived summaries. The `collision_assessment` column in [episodes.csv](episodes.csv) gives the basis for each decision. The archive lacks a continuous force trace for every physics substep. We counted unresolved contacts as collisions and left unavailable onset counts blank. A full run with the revised monitor is needed to confirm the estimate.

## Run details

The [frozen cohort](cohort.json) contains ten episodes per task. The policy used GPT-6.2-Astra at high effort with limits of 50 model calls and 600 seconds per episode. The runner recorded the first successful goal check, then monitored the remaining controls, including up to ten settling controls. Times cover environment and harness initialization, model calls and execution through termination. They exclude segmenter loading, GPU warmup and video encoding.

| Population | Queries | Complete / missing usage | Known retries | Input tokens | Output tokens | Reasoning tokens | Visible tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| All 100 episodes | 1,476 | 1,471 / 5 | 1 | 10,752,422 | 371,743 | 169,339 | 202,404 |
| 80 estimated successes | 985 | 985 / 0 | 1 | 6,974,579 | 233,954 | 101,133 | 132,821 |

Token totals cover responses with complete usage records. Visible tokens equal output tokens minus reasoning tokens.

The [raw monitor logs](test/) and [receipts](receipts/) preserve the original execution evidence. Use [results.json](results.json) and [episodes.csv](episodes.csv) for the revised scores. Both mark this assessment as `offline_estimate`.

[Offline verification](../v3_p22_gpu_stock_smoke/offline_corrected/summary.json) · [Stock development run](../v3_p22_gpu_stock_smoke/STOCK.md) · [Stock validation](../v3_p22_gpu_stock_smoke/candidate_a16c8b25cc76001a/STOCK.md)
