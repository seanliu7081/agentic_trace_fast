# v3_p22_gpu · LIBERO10-Collision

The frozen cohort achieved **67/100** successes without a scene collision. Those episodes averaged **187.8 s** of execution and **11.67 model queries**.

## Comparison

| Placement | Success without collision | Mean execution (s) | Mean model queries |
|---|---:|---:|---:|
| v3_p22_gpu | 67% | 187.8 | 11.67 |
| P2.2 | 74% | 233.0 | 11.97 |
| v3_turbo_gpu_r2 | 66% | 149.7 | 9.89 |

The P2.2 and v3_turbo_gpu_r2 values are the supplied reference results. Each row averages time and queries over its own collision-free successes.

## Tasks

| Task | Clean successes / episodes | Success rate | Mean execution (s) | Mean queries |
|---|---:|---:|---:|---:|
| T00 | 10 / 10 | 100% | 167.3 | 10.20 |
| T01 | 8 / 10 | 80% | 168.0 | 9.50 |
| T02 | 6 / 10 | 60% | 321.2 | 21.17 |
| T03 | 0 / 10 | 0% | — | — |
| T04 | 8 / 10 | 80% | 226.8 | 13.12 |
| T05 | 8 / 10 | 80% | 139.8 | 8.38 |
| T06 | 9 / 10 | 90% | 159.9 | 10.67 |
| T07 | 10 / 10 | 100% | 179.9 | 12.00 |
| T08 | 8 / 10 | 80% | 183.6 | 11.12 |
| T09 | 0 / 10 | 0% | — | — |

Across the 100 episodes, 90 reached a LIBERO goal at least once and 72 remained scene-collision-free. In a secondary check, 79 policies explicitly finished with the goal still true after ten settling controls. Of these, 59 also remained scene-collision-free.

## Model accounting

| Population | Logical queries | Complete / missing usage | Known retries | Input | Output | Reasoning | Visible | Visible / complete response |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All 100 episodes | 1,476 | 1,471 / 5 | 1 | 10,752,422 | 371,743 | 169,339 | 202,404 | 137.6 |
| Collision-free successes | 782 | 782 / 0 | 0 | 5,485,019 | 180,289 | 76,649 | 103,640 | 132.5 |

Logical queries use the runner's per-episode call count. Token sums cover responses with complete provider usage. Visible output equals output minus reasoning. Known retries come from saved response records. Token use by failed attempts and calls missing complete usage remains unknown.

## Frozen evaluation

Source commit `40121bdeb37e38ff9d094c42c2fecf109b18741e`, runtime SHA-256 `a16c8b25cc76001a6f1ca0b805aae5725f52bec9ae18cb5ddcb8fb6d4afa995e`, observer SHA-256 `affebb923eb122edf53cee5f88b804739c87b4ea9eb1992987810195664a6ef7`, benchmark commit `9225d77bb53d17751581d8196d4b8db939b3ac35`.

The scene-contact-v3 monitor covers the entire episode. The runner records goal success at the first successful LIBERO check during execution or settling. The canonical aggregator conditions execution time and queries on success without collision. Timing starts before environment and harness initialization and includes model calls, execution and settling through termination. Segmenter loading and GPU warmup precede the timer. Video encoding follows it.

## Development gate and cohort integrity

All 485 offline and GPU tests passed. The first development build retained Turbo's shorter model history and 140-character reason field. The frozen build restores the native P2.2 history and 500-character field. Both builds ran the same four Stock init-0 tasks. Only the corrected build supplied this blind cohort. The frozen preset keeps distinct endpoint poses, native multi-seed IK and native search-before-seed priority. [Offline verification](../v3_p22_gpu_stock_smoke/offline_corrected/summary.json) · [First development run](../v3_p22_gpu_stock_smoke/STOCK.md) · [Frozen Stock run](../v3_p22_gpu_stock_smoke/candidate_a16c8b25cc76001a/STOCK.md)

The frozen Stock build retained the same two ten-control settled successes as P2.2. Bowl-to-plate took 46.4 s versus 73.5 s and top-drawer-with-bowl took 194.0 s versus 244.1 s. Both Stock contact logs recorded zero robot penetrations over 1 mm. With 48 complete usage receipts for 49 calls, visible output averaged 147.0 tokens per completed response versus 351.1 over the four matched P2.2 episodes. All 19 TRACE service requests completed in under one second, with a median of 177.3 ms and maximum of 575.2 ms.

Each blind episode had exactly one launch. GPUs 0, 1, 2 and 3 executed 27, 28, 23 and 22 episodes respectively, with zero same-GPU overlap. All 100 videos contained frames. An independent replay of the official aggregation over the 100 recorded collision files matched all suite and per-task fields in the canonical results.

[Canonical metrics](results.json) · [Per-episode records](episodes.csv) · [Frozen cohort](cohort.json)
