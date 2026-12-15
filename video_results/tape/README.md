# B · Unseen duct tape · 30→50

**T1 + T3 had 7.5% lower MSE than Joint Transformer** across all 50 frames. At frame 50, T1 + T3 had the lower mean error. T1 + T3 won overall on 1 of 3 seeds (43).

Duct tape at 35 positions. Every test position and angle was seen together on both wood training surfaces. No tape or metal entered training or validation. Tape at held-out or validation coordinates was excluded. This report covers 50,827 windows from 390 grasps. Median elapsed time at lead 50 was 499.56 ms.

[Low change](#low-change) · [Typical change](#typical-change) · [High change](#high-change) · [Lead curves](#lead-curves) · [Paired errors](#paired-errors) · [Failure cases](#failure-cases) · [Methods](../../VIDEO.md)

## Paired trajectories

Each chart shows one taxel in original sensor counts. X, Y and Z have separate scales. Both model traces use seed 42 and the same 30 observed frames. Frame zero is the last observation. The next 50 readings are held out. Windows were selected by observed change alone, before comparing forecasts. The start index is zero-based within a grasp.

### Low change

**B01 · Duct tape on wood · (120, 15) · Taxel 15**

![B01 low observed change on Duct tape on wood, taxel 15 in sensor counts](B01.png)

**B02 · Duct tape on wood · (140, 10) · Taxel 3**

![B02 low observed change on Duct tape on wood, taxel 3 in sensor counts](B02.png)

The observed Z trace is nearly flat at the boundary. Both models miss most of the subsequent 2,870-count fall. At frame 50, measured Z was 38,892 counts. The joint forecast was 41,353, T1 + T3 was 41,969 and persistence was 41,762.

**B03 · Duct tape on wood · (65, 10) · Taxel 8**

![B03 low observed change on Duct tape on wood, taxel 8 in sensor counts](B03.png)

**B04 · Duct tape on wood · (85, 25) · Taxel 4**

![B04 low observed change on Duct tape on wood, taxel 4 in sensor counts](B04.png)

### Typical change

**B05 · Duct tape on wood · (45, 0) · Taxel 7 · Repeated from #4**

![B05 typical observed change on Duct tape on wood, taxel 7 in sensor counts](B05.png)

Both forecasts drift down on Z despite a small rise in the measured value. At frame 50, measured Z was 51,248 counts. The joint forecast was 51,203, T1 + T3 was 51,196 and persistence was 51,222.

**B06 · Duct tape on wood · (15, 30) · Taxel 11**

![B06 typical observed change on Duct tape on wood, taxel 11 in sensor counts](B06.png)

**B07 · Duct tape on wood · (100, 20) · Taxel 16**

![B07 typical observed change on Duct tape on wood, taxel 16 in sensor counts](B07.png)

**B08 · Duct tape on wood · (60, 0) · Taxel 13**

![B08 typical observed change on Duct tape on wood, taxel 13 in sensor counts](B08.png)

### High change

**B09 · Duct tape on wood · (90, 0) · Taxel 7 · Repeated from #4**

![B09 high observed change on Duct tape on wood, taxel 7 in sensor counts](B09.png)

**B10 · Duct tape on wood · (120, 30) · Taxel 17**

![B10 high observed change on Duct tape on wood, taxel 17 in sensor counts](B10.png)

**B11 · Duct tape on wood · (40, 10) · Taxel 20**

![B11 high observed change on Duct tape on wood, taxel 20 in sensor counts](B11.png)

The joint model captures much of the decline in Z. Both models miss the decline in Y. At frame 50, measured Z was 50,496 counts. The joint forecast was 50,517, T1 + T3 was 50,559 and persistence was 50,589.

**B12 · Duct tape on wood · (15, 15) · Taxel 9**

![B12 high observed change on Duct tape on wood, taxel 9 in sensor counts](B12.png)

## Lead curves

The curves show the mean across seeds 42, 43 and 44. Accuracy counts individual readings within the threshold. Skill is the percentage reduction in MSE relative to repeating the last observation. Negative values mean the predictor lost to persistence. Tables show the mean and sample SD across seeds, with a single value for deterministic persistence.

![Accuracy at the 0.05 training SD tolerance](accuracy.png)

![Prediction skill relative to last-reading persistence](skill.png)

Persistence MSE was positive at all 50 leads.

### Primary accuracy · ±0.05 training SD

| Predictor | All leads | Frame 50 |
|---|---:|---:|
| Joint Transformer | 93.81% ± 0.08% | 91.44% ± 0.22% |
| T1 + T3 | 94.61% ± 0.09% | 92.61% ± 0.17% |
| Persistence | 92.65% | 90.59% |

### Reference accuracy · ±0.10 training SD

The reference table uses the same predictions with the original tolerance from [issue #4](../../MATERIAL_AXIS.md). The original seed-42 results can be compared directly in the [per-seed table](../metrics.csv).

| Predictor | All leads | Frame 50 |
|---|---:|---:|
| Joint Transformer | 96.78% ± 0.07% | 95.10% ± 0.23% |
| T1 + T3 | 97.15% ± 0.04% | 95.68% ± 0.08% |
| Persistence | 95.81% | 94.26% |

## Paired errors

MSE is in squared training SD units. Differences are joint minus T1 + T3 on identical windows. Negative values favour the joint model. SD is the sample standard deviation across three seeds, including for the paired differences.

| Seed | Joint MSE | T1 + T3 MSE | Difference | Joint at 50 | T1 + T3 at 50 | Difference at 50 |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 0.005635 | 0.006382 | -0.000748 | 0.016047 | 0.018084 | -0.002038 |
| 43 | 0.008738 | 0.006255 | +0.002483 | 0.022627 | 0.018177 | +0.004450 |
| 44 | 0.006285 | 0.006474 | -0.000189 | 0.016959 | 0.018017 | -0.001057 |
| Mean ± SD | 0.006886 ± 0.001636 | 0.006370 ± 0.000110 | 0.000515 ± 0.001727 | 0.018544 ± 0.003565 | 0.018093 ± 0.000081 | 0.000452 ± 0.003497 |

Persistence MSE was 0.011515 overall and 0.029605 at frame 50.

| Predictor | Overall skill | Skill at frame 50 | Grasps beating persistence |
|---|---:|---:|---:|
| Joint Transformer | 40.20% ± 14.21% | 37.36% ± 12.04% | 338/390 |
| T1 + T3 | 44.68% ± 0.96% | 38.89% ± 0.27% | 340/390 |

## Failure cases

The joint model had higher error than T1 + T3 on 182 of 390 grasps. Both models lost to persistence on 32. These trial-level diagnostics use the mean MSE across seeds. The gallery was frozen independently of these errors.

The largest joint-model loss relative to T1 + T3 occurred on `/woodBarTape/Pose_135_30_90/Slip_counterclock/Exp9`. MSE was 0.100527 for the joint model, 0.044191 for T1 + T3 and 0.062699 for persistence.

On `/woodBarTape/Pose_150_15_90/Slip_counterclock/Exp1`, even the better of the two models scored 0.002152 versus 0.000730 for persistence.

[Trial scores](../trials.csv) · [All leads by seed](../leads_by_seed.csv) · [Examples](../examples.json) · [Trajectory readings](../trajectories.csv) · [Parameter counts and cost](../../VIDEO.md#compute)
