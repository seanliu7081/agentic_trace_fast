# v3_p22_gpu · LIBERO10-Collision

We estimate **80/100 collision-free successes (80%)** under [`337099c`](https://github.com/seanliu7081/Libero10-Collision/blob/337099c362ae88a94a0eca9155f03ecf3b65a4d4/docs/EVALUATION.md). The original run measured **67/100 (67%)** under [`9225d77`](https://github.com/seanliu7081/Libero10-Collision/tree/9225d77bb53d17751581d8196d4b8db939b3ac35). Both revisions use the name `scene-contact-v3`.

## How the estimate changes the score

Of 100 episodes, 90 reached a LIBERO goal. The original monitor flagged collisions in 23 of those 90. We kept the 67 recorded collision-free successes and identified 13 more whose recorded collisions fall outside the revised rules. Each episode appears once below.

| Revised rule | Additional successes | Episode IDs |
|---|---:|---|
| The only contact above threshold lasted one physics substep. The [new rule](https://github.com/seanliu7081/Libero10-Collision/blob/337099c362ae88a94a0eca9155f03ecf3b65a4d4/libero10_collision/collision.py#L803-L824) requires five consecutive substeps. All three contacts occurred after the first successful goal check. | 3 | [T02/008](test/t02/ep008/collision.json), [T05/009](test/t05/ep009/collision.json), [T08/004](test/t08/ep004/collision.json) |
| Every flagged contact peaked below the applicable [15 N threshold](https://github.com/seanliu7081/Libero10-Collision/blob/337099c362ae88a94a0eca9155f03ecf3b65a4d4/libero10_collision/collision.py#L620-L644). | 9 | T03/000, 001, 004, 006, 007, 008, 009 and T09/005, 006 |
| The [microwave cavity rule](https://github.com/seanliu7081/Libero10-Collision/blob/337099c362ae88a94a0eca9155f03ecf3b65a4d4/tests/test_contact_classification.py#L151-L172) permits finger-pad contact with `microwave_1_g6`. The revised monitor classified the only recorded pair as `container_gripper_insertion` despite its 17.28 N peak. | 1 | [T09/008](test/t09/ep008/collision.json) |

**Limits of the estimate.** We reviewed archived contact summaries. They contain peak forces, counts and contact onsets, but lack the full force history needed to reconstruct every five-substep streak or reassess previously exempt contacts. We retained the original classifications for all other episodes. Confirming the exact revised score requires running the updated monitor at every physics substep.

The separate **79/100** figure counts policies that explicitly finished with the goal still true after ten settling controls. That check includes episodes with collisions. Of those 79, 59 were collision-free under the original monitor.

## Results by task

Each task has ten episodes. Time and query means use the original full episode logs for the estimated successes, including any steps after the first successful goal check. We did not rerun any full episodes.

| Task | Measured successes (`9225d77`) | Estimated successes (`337099c`) | Mean execution (s) | Mean queries |
|---|---:|---:|---:|---:|
| T00 | 10 | 10 | 167.3 | 10.20 |
| T01 | 8 | 8 | 168.0 | 9.50 |
| T02 | 6 | 7 | 299.3 | 19.86 |
| T03 | 0 | 7 | 217.3 | 13.57 |
| T04 | 8 | 8 | 226.8 | 13.12 |
| T05 | 8 | 9 | 138.4 | 8.67 |
| T06 | 9 | 9 | 159.9 | 10.67 |
| T07 | 10 | 10 | 179.9 | 12.00 |
| T08 | 8 | 9 | 185.1 | 11.00 |
| T09 | 0 | 3 | 469.0 | 25.00 |
| **All 100** | **67** | **80** | **200.1** | **12.31** |

## Original comparison

| Placement | Success without collision | Mean execution (s) | Mean model queries |
|---|---:|---:|---:|
| v3_p22_gpu | 67% | 187.8 | 11.67 |
| P2.2 | 74% | 233.0 | 11.97 |
| v3_turbo_gpu_r2 | 66% | 149.7 | 9.89 |

The original monitor recorded 72 collision-free episodes, of which 67 reached the goal. P2.2 and v3_turbo_gpu_r2 are supplied reference results. Neither has been reassessed under `337099c`, so comparing them directly with the 80% estimate would mix protocols. Each row averages time and queries over its own collision-free successes.

## Model accounting

| Population | Logical queries | Complete / missing usage | Known retries | Input | Output | Reasoning | Visible | Visible / complete response |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All 100 episodes | 1,476 | 1,471 / 5 | 1 | 10,752,422 | 371,743 | 169,339 | 202,404 | 137.6 |
| 67 measured successes | 782 | 782 / 0 | 0 | 5,485,019 | 180,289 | 76,649 | 103,640 | 132.5 |
| 80 estimated successes | 985 | 985 / 0 | 1 | 6,974,579 | 233,954 | 101,133 | 132,821 | 134.8 |

Logical queries use the runner's per-episode call count. Token sums cover responses with complete provider usage. Visible output equals output minus reasoning. Known retries come from saved response records. Token use by failed attempts and calls missing complete usage remains unknown.

## Original frozen evaluation

Source commit `40121bdeb37e38ff9d094c42c2fecf109b18741e`, runtime SHA-256 `a16c8b25cc76001a6f1ca0b805aae5725f52bec9ae18cb5ddcb8fb6d4afa995e`, observer SHA-256 `affebb923eb122edf53cee5f88b804739c87b4ea9eb1992987810195664a6ef7`, benchmark commit `9225d77bb53d17751581d8196d4b8db939b3ac35`.

The scene-contact-v3 monitor covers the entire episode. The runner records goal success at the first successful LIBERO check during execution or settling. The canonical aggregator conditions execution time and queries on success without collision. Timing starts before environment and harness initialization and includes model calls, execution and settling through termination. Segmenter loading and GPU warmup precede the timer. Video encoding follows it.

## Development gate and cohort integrity

All 485 offline and GPU tests passed. The first development build retained Turbo's shorter model history and 140-character reason field. The frozen build restores the native P2.2 history and 500-character field. Both builds ran the same four Stock init-0 tasks. Only the corrected build supplied this blind cohort. The frozen preset keeps distinct endpoint poses, native multi-seed IK and native search-before-seed priority. [Offline verification](../v3_p22_gpu_stock_smoke/offline_corrected/summary.json) · [First development run](../v3_p22_gpu_stock_smoke/STOCK.md) · [Frozen Stock run](../v3_p22_gpu_stock_smoke/candidate_a16c8b25cc76001a/STOCK.md)

The frozen Stock build retained the same two ten-control settled successes as P2.2. Bowl-to-plate took 46.4 s versus 73.5 s and top-drawer-with-bowl took 194.0 s versus 244.1 s. Both Stock contact logs recorded zero robot penetrations over 1 mm. With 48 complete usage receipts for 49 calls, visible output averaged 147.0 tokens per completed response versus 351.1 over the four matched P2.2 episodes. All 19 TRACE service requests completed in under one second, with a median of 177.3 ms and maximum of 575.2 ms.

Each blind episode had exactly one launch. GPUs 0, 1, 2 and 3 executed 27, 28, 23 and 22 episodes respectively, with zero same-GPU overlap. All 100 videos contained frames. An independent replay of the official aggregation over the 100 recorded collision files matched all suite and per-task fields in the canonical results.

The archived files retain the original `9225d77` results. To reproduce the estimate, take the rows with `success_wo_collision=True` in [episodes.csv](episodes.csv), add the 13 episode IDs listed above and average `execution_time_s` and `model_queries` across those 80 rows.

[Original metrics](results.json) · [Per-episode records](episodes.csv) · [Frozen cohort](cohort.json)
