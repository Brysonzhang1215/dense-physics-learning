# A · Unseen positions · 30→50

**T1 + T3 had 15.6% lower MSE than Joint Transformer** across all 50 frames. At frame 50, T1 + T3 had the lower mean error. T1 + T3 won overall on 3 of 3 seeds (42, 43, 44).

All five training objects at 14 held-out position groups. The two wood surfaces share ten withheld coordinates. The other four groups come from the brush and both cans. This report covers 44,246 windows from 340 grasps. Median elapsed time at lead 50 was 499.71 ms.

[Low change](#low-change) · [Typical change](#typical-change) · [High change](#high-change) · [Lead curves](#lead-curves) · [Paired errors](#paired-errors) · [Failure cases](#failure-cases) · [Methods](../../VIDEO.md)

## Paired trajectories

Each chart shows one taxel in original sensor counts. X, Y and Z have separate scales. Both model traces use seed 42 and the same 30 observed frames. Frame zero is the last observation. The next 50 readings are held out. Windows were selected by observed change alone, before comparing forecasts. The start index is zero-based within a grasp.

### Low change

**A01 · Bare wood · (55, 30) · Taxel 5**

![A01 low observed change on Bare wood, taxel 5 in sensor counts](A01.png)

**A02 · Baking paper on wood · (145, 20) · Taxel 10**

![A02 low observed change on Baking paper on wood, taxel 10 in sensor counts](A02.png)

**A03 · Bare wood · (90, 30) · Taxel 11**

![A03 low observed change on Bare wood, taxel 11 in sensor counts](A03.png)

**A04 · Baking paper on wood · (30, 0) · Taxel 13**

![A04 low observed change on Baking paper on wood, taxel 13 in sensor counts](A04.png)

### Typical change

**A05 · Bare wood · (100, 0) · Taxel 7 · Repeated from #4**

![A05 typical observed change on Bare wood, taxel 7 in sensor counts](A05.png)

**A06 · Pringles can · (225, 45) · Taxel 24**

![A06 typical observed change on Pringles can, taxel 24 in sensor counts](A06.png)

**A07 · Baking paper on wood · (50, 5) · Taxel 1**

![A07 typical observed change on Baking paper on wood, taxel 1 in sensor counts](A07.png)

**A08 · Pringles can · (240, 45) · Taxel 18**

![A08 typical observed change on Pringles can, taxel 18 in sensor counts](A08.png)

The joint forecast follows the rise in Z while T1 + T3 predicts a fall. Both miss the fall in X. At frame 50, measured Z was 49,366 counts. The joint forecast was 49,499, T1 + T3 was 43,093 and persistence was 46,437.

### High change

**A09 · Bare wood · (150, 30) · Taxel 12 · Repeated from #4**

![A09 high observed change on Bare wood, taxel 12 in sensor counts](A09.png)

**A10 · Coke can · (90, 15) · Taxel 18**

![A10 high observed change on Coke can, taxel 18 in sensor counts](A10.png)

Z drops by 12,688 counts after the forecast boundary. Both models stay within 125 counts of the last observation at frame 50. At frame 50, measured Z was 38,058 counts. The joint forecast was 50,818, T1 + T3 was 50,623 and persistence was 50,746.

**A11 · Baking paper on wood · (75, 30) · Taxel 17**

![A11 high observed change on Baking paper on wood, taxel 17 in sensor counts](A11.png)

**A12 · Brush · (135, 15) · Taxel 6**

![A12 high observed change on Brush, taxel 6 in sensor counts](A12.png)

Both models predict too large a drop in Z. Repeating the last reading is closer here. At frame 50, measured Z was 43,497 counts. The joint forecast was 36,105, T1 + T3 was 41,184 and persistence was 44,805.

## Lead curves

The curves show the mean across seeds 42, 43 and 44. Accuracy counts individual readings within the threshold. Skill is the percentage reduction in MSE relative to repeating the last observation. Negative values mean the predictor lost to persistence. Tables show the mean and sample SD across seeds, with a single value for deterministic persistence.

![Accuracy at the 0.05 training SD tolerance](accuracy.png)

![Prediction skill relative to last-reading persistence](skill.png)

Persistence MSE was positive at all 50 leads.

### Primary accuracy · ±0.05 training SD

| Predictor | All leads | Frame 50 |
|---|---:|---:|
| Joint Transformer | 92.92% ± 0.09% | 90.49% ± 0.19% |
| T1 + T3 | 93.90% ± 0.11% | 92.00% ± 0.18% |
| Persistence | 92.50% | 90.75% |

### Reference accuracy · ±0.10 training SD

The reference table uses the same predictions with the original tolerance from [issue #4](../../MATERIAL_AXIS.md). The original seed-42 results can be compared directly in the [per-seed table](../metrics.csv).

| Predictor | All leads | Frame 50 |
|---|---:|---:|
| Joint Transformer | 96.22% ± 0.07% | 94.65% ± 0.18% |
| T1 + T3 | 96.77% ± 0.07% | 95.48% ± 0.11% |
| Persistence | 95.87% | 94.50% |

## Paired errors

MSE is in squared training SD units. Differences are joint minus T1 + T3 on identical windows. Negative values favour the joint model. SD is the sample standard deviation across three seeds, including for the paired differences.

| Seed | Joint MSE | T1 + T3 MSE | Difference | Joint at 50 | T1 + T3 at 50 | Difference at 50 |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 0.030069 | 0.026179 | +0.003889 | 0.069076 | 0.055099 | +0.013977 |
| 43 | 0.040303 | 0.029745 | +0.010558 | 0.087071 | 0.059867 | +0.027203 |
| 44 | 0.029760 | 0.028612 | +0.001148 | 0.064036 | 0.061082 | +0.002955 |
| Mean ± SD | 0.033377 ± 0.006000 | 0.028179 ± 0.001822 | 0.005199 ± 0.004840 | 0.073394 ± 0.012109 | 0.058683 ± 0.003162 | 0.014712 ± 0.012141 |

Persistence MSE was 0.029937 overall and 0.064094 at frame 50.

| Predictor | Overall skill | Skill at frame 50 | Grasps beating persistence |
|---|---:|---:|---:|
| Joint Transformer | -11.49% ± 20.04% | -14.51% ± 18.89% | 252/340 |
| T1 + T3 | 5.87% ± 6.09% | 8.44% ± 4.93% | 249/340 |

### Error by object

Each object’s MSE uses all its test windows, with equal weight for each seed.

| Object | Windows | Joint | T1 + T3 | Persistence |
|---|---:|---:|---:|---:|
| Brush | 1,285 | 0.100780 | 0.011456 | 0.004922 |
| Coke can | 1,311 | 0.251546 | 0.349534 | 0.269654 |
| Pringles can | 2,629 | 0.093345 | 0.106335 | 0.262490 |
| Baking paper on wood | 15,701 | 0.016606 | 0.007948 | 0.011102 |
| Bare wood | 23,320 | 0.021930 | 0.015845 | 0.004302 |

## Failure cases

The joint model had higher error than T1 + T3 on 186 of 340 grasps. Both models lost to persistence on 64. These trial-level diagnostics use the mean MSE across seeds. The gallery was frozen independently of these errors.

The largest joint-model loss relative to T1 + T3 occurred on `/brush/Pose_135_15_90/Slip_counterclock/Exp9`. MSE was 0.318679 for the joint model, 0.034083 for T1 + T3 and 0.020027 for persistence.

On `/woodBar/Pose_150_30_90/Slip_counterclock/Exp8`, even the better of the two models scored 0.277625 versus 0.016894 for persistence.

[Trial scores](../trials.csv) · [All leads by seed](../leads_by_seed.csv) · [Examples](../examples.json) · [Trajectory readings](../trajectories.csv) · [Parameter counts and cost](../../VIDEO.md#compute)
