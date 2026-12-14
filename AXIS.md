# Forecasting 30 tactile frames at unfamiliar positions

**The combined Transformer had the lowest mean validation MSE. T1 alone improved more positions.** Across three paired seeds, adding both cross-axis attention and the current reading cut MSE by 38.8% against a fresh independent-channel Transformer. That advantage over T1 alone was concentrated in two positions. For a new-position study I would confirm T1 alongside the combined model and the independent baseline.

This is a development comparison for [issue #3](https://github.com/Brysonzhang1215/dense-physics-learning/issues/3). The 483,455 training and 19,633 validation windows came from disjoint grasp positions. We left the previously scored outer and material tests untouched. Lower forecast error alone cannot establish physical understanding.

## Selected checkpoints

All percentages in the first table are MSE reductions. Persistence scores 0.037710. The [published width-24 Transformer](LONG30.md) scores 0.020019, reproduced on CPU from its epoch-23 selection checkpoint. The fresh seed-42 Transformer scored 0.020174. Each matched comparison uses the same seeds, starting at 42. SD is the sample standard deviation across seeds, with no averaging of forecasts. A position win compares the seed-mean MSE for the same group against the matched Transformer.

| Architecture | Params | Seeds | MSE ± SD | vs persistence | vs published | vs matched | Position wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformer | 10,380 | 3 | 0.021240 ± 0.000942 | 43.7% | -6.1% | — | — |
| Shared MLP | 8,900 | 1 | 0.020429 | 45.8% | -2.0% | -1.3% | 6/8 |
| T1 · axes | 12,828 | 3 | 0.014160 ± 0.000965 | 62.4% | 29.3% | 33.3% | 6/8 |
| T3 · state | 10,428 | 3 | 0.016396 ± 0.001707 | 56.5% | 18.1% | 22.8% | 4/8 |
| T1 + T3 | 12,876 | 3 | 0.013008 ± 0.002503 | 65.5% | 35.0% | 38.8% | 4/8 |
| T2 · taxels | 12,828 | 3 | 0.021007 ± 0.001130 | 44.3% | -4.9% | 1.1% | 5/8 |
| T4 · depth | 15,252 | 3 | 0.019290 ± 0.000269 | 48.8% | 3.6% | 9.2% | 6/8 |
| T5 · GRU | 9,183 | 3 | 0.020254 ± 0.000515 | 46.3% | -1.2% | 4.6% | 4/8 |

![Full training and validation curves for the first four runs](axis_results/learning_curves.png)

[Follow-up curves](axis_results/followup/learning_curves.png) · [Per-seed results](axis_results/comparison.csv) · [All matched steps](axis_results/common_steps.csv) · [Leads](axis_results/lead_scores.png) and [follow-ups](axis_results/followup/lead_scores.png) · [Observed and predicted traces](axis_results/forecasts.png) and [follow-ups](axis_results/followup/forecasts.png)

## What changed

- **T1** won on every seed. At exactly 18,890 updates, its mean MSE was 0.016996 against 0.023980 for the matched Transformer. At the selected checkpoints the mean error at frame 30 fell from 0.060769 to 0.041408. Disabling cross-axis attention only at inference raised T1 MSE to 0.02889. The independently trained control scored 0.02124. This distinction matters because turning a block off changes what the trained readout receives.
- **T3** selected epochs 2, 3 and 2. At epoch 10 its mean MSE had climbed to 0.042548, worse than persistence. Selected high-offset MSE fell from 0.03821 to 0.02436, but ordinary-offset MSE rose from 0.00569 to 0.00910. The level input helped some contacts and introduced sensitivity elsewhere. Removing it at inference yielded 0.04770.
- **T1 + T3** lowered pooled MSE by 8.1% relative to T1. It beat T1 on two of three seeds, two of eight positions and 32 of 130 grasps. The paired position interval for this gain was −25.1% to +12.4%. The interaction in MSE units (combined − T1 − T3 + independent) was +0.004275, +0.004003 and +0.002798. The two changes delivered overlapping gains. T1 alone had lower mean absolute error (0.01158 vs 0.01216). Without mixing, state or both at inference, the combined model scored 0.01876, 0.04012 and 0.04139 respectively.
- **T2** shared information across 24 taxels per axis and patch with the same parameter count as T1 and no assumed grid. It cut pooled error by just 1.1%, yet did well outside the dominant position. Disabling taxel mixing raised its mean MSE to 0.02605.
- **T4** added a second temporal block. The 9.2% mean reduction was smaller than T1's, but this was the only model whose descriptive position interval excluded zero.
- **T5** used a 16-unit autonomous GRU after the temporal encoder. Its frame-30 MSE was 0.05781 versus 0.06077 for the independent Transformer on identical origins. All hidden states stayed within ±1, with final predicted RMS change 0.134–0.140 across seeds. It missed the tiny real-example check and passed the synthetic fallback. [Architecture and diagnostic history](AXIS_METHODS.md#recurrent-check).

![Changes across initialisations and position groups](axis_results/repeatability.png)

## Why one position matters

The original model incurred 87.2% of its squared error to `pringlesCan/0/45`, just 1,519 of 19,633 windows. One grasp there, `Slip_clock/Exp2`, contributed 20.3%. The 698 abrupt windows carried 87.3% of total error. High offsets, abrupt motion and the dominant position overlap. T1 cut mean abrupt-window MSE from 0.52518 to 0.33607 against the matched Transformer. Its low-movement MSE remained about 0.00023.

[Taxel 12’s Y channel](axis_results/channels.json) had the smallest training SD of all 72 channels, 223 raw counts against a median of 1,788. At the dominant position it ranged from −39.4 to +39.9 training SDs. That channel accounted for 80.0% of original standardised squared error and 5.1% of raw squared error. Normalisation and unusually large changes both matter. There is insufficient evidence to diagnose sensor failure.

| Architecture | Without (0,45) can¹ | Without 12Y¹ | Raw RMSE | Grouped 95% interval¹ | Trials won¹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Transformer | — | — | 128.33 | — | — |
| Shared MLP | 3.5% | 1.0% | 127.07 | -1.8% to 6.9% | 86/130 |
| T1 · axes | 11.6% | 9.3% | 120.88 | -4.7% to 35.8% | 91/130 |
| T3 · state | -12.7% | -8.3% | 127.62 | -30.7% to 27.0% | 54/130 |
| T1 + T3 | -2.8% | 0.8% | 123.76 | -15.4% to 43.5% | 47/130 |
| T2 · taxels | 16.4% | 13.2% | 119.67 | -0.9% to 22.4% | 57/130 |
| T4 · depth | 3.6% | 3.1% | 126.03 | 1.0% to 9.8% | 87/130 |
| T5 · GRU | -0.3% | 1.0% | 126.55 | -2.7% to 5.3% | 69/130 |

¹ Percentages compare against the matched Transformer. The first two columns exclude the dominant position or just taxel 12 Y, without changing the selected weights. Raw RMSE averages each seed’s pooled RMSE in sensor counts. Intervals use all positions. Except for T4, each interval includes zero. Eight groups leave considerable uncertainty about transfer. [Paired bootstrap and per-seed scores](axis_results/comparison.json).

## Compute and next test

Two RTX 4090s ran in parallel at $0.89/hour each. [Rental log](axis_results/runtime.json) · [Timings, tests, weights and reproduction](AXIS_METHODS.md). The estimate is **$6.02 for issue #3**, including the unsuccessful 5090 startup, disks, volume and about $1.67 after the final run. A five-minute monitoring wait spanned about 65 minutes on the rental clock. All three pods and the volume returned 404 after deletion. At the cost check, $4.34 had posted. The conservative investigation total including earlier work is about $7.68 against the $10 limit.

For confirmation, freeze T1, T1 + T3 and the independent Transformer before collecting [new grasp positions and a new material](AXIS_METHODS.md#confirmation-plan). Treat the current ranking as provisional.
