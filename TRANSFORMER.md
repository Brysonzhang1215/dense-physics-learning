# Transformer vs shared MLP

**The Transformer learned, with no clear overall advantage over the MLP.** Its mean squared error was 3.9% lower on unseen positions and 4.8% higher on the metal bar. I would keep the less computationally expensive MLP as the default and consider the Transformer when the goal is prediction at new grasp positions. The latter result comes from only five spatial groups.

| Split | Last reading | Shared MLP | Transformer | Transformer reduction vs last reading |
|---|---:|---:|---:|---:|
| Validation | 0.005923 | **0.001763** | 0.001772 | 70.1% |
| Unseen positions | 0.012050 | 0.007504 | **0.007210** | 40.2% |
| Metal bar | 0.000897 | **0.000318** | 0.000333 | 62.9% |

The table reports normalised MSE over all eligible windows. Against the last reading the Transformer improved 61 of 75 unseen-position grasps and 339 of 340 metal grasps. Against the MLP, those counts were 46 and 35. No test result was used to select a checkpoint.



![Loss curve and relative error at each forecast step](debug_results/attention/loss.png)

## Learning and attention

The Transformer reduced validation MSE by **70.1%** against copying the last frame. The best epoch was 28 of 30. Replaying the selected GPU checkpoint on CPU gave 0.00177247 across all 22,233 validation windows. All 130 validation grasps improved over copying the last reading. Only 20 of them improved over the shared MLP. A few high-error grasps have a large influence on the overall MSE.

On validation, the Transformer had lower error on leads 3–7. The largest relative advantage was 2.6% at lead 4. The MLP had lower error at leads 1–2 and 8–10. The 0.55% overall validation gap is small compared with the variation seen across earlier MLP seeds.

| Same validation checkpoint | Normalised MSE |
|---|---:|
| Full Transformer | 0.001772 |
| Attention output disabled | 0.003448 |
| Only the jointly trained linear branch | 0.004784 |
| Last observation repeated | 0.005923 |
| Learned corrections swapped between grasps | 0.009594 |

The trained network relies on attention. Removing it at inference increased MSE by 95%. These interventions keep the other weights fixed. They cannot tell us how well a separate model trained without attention would do. The independently trained MLP is the practical comparison.

## How it works

The Transformer uses 6,900 parameters. The [shared MLP](LEARNING.md) has 7,020. Both consume 30 observed frames and predict the next 10 over 72 channels. Each channel uses the same weights. Both start as an exact copy of the last reading and learn a correction from temporal differences. The output is scored against the absolute future readings using mean squared error after channel standardisation.

The [encoder](tactile_transformer.py) groups the 29 observed differences plus a leading zero into six tokens of five increments. The attention branch divides by the RMS of the observed differences, with a small floor. It embeds each token into 24 dimensions, adds learned positions, and runs one pre-norm Transformer block with three heads and a 48-unit GELU feedforward layer. Every token is in the observed history. A readout over all tokens predicts the ten corrections and restores the scale. A parallel linear filter sees the original differences.

## Controls and limitations

- Both models use the [same frozen trial manifest](results/manifest.json), training-only scaler during selection, seed 42, FP32, AdamW with learning rate 0.001 and weight decay 0.0001, global gradient norm limit 1 and batches of up to 256. Selection uses 547,655 training windows across 3,210 grasps and 22,233 validation windows across 130 grasps. Training and validation curves use the same weights at each epoch.
- The Transformer trained for up to 30 epochs with early stopping after 10 epochs without improvement. The prior MLP stopped at epoch 29 with a best score at epoch 19. Each model was reinitialised and refitted for its own selected duration on all 569,888 development windows. The test data stayed outside fitting and normalisation. Both tests have been evaluated before in this project. This is a one-seed comparison.
- The unseen-position test covers 75 grasps in seven object poses, or five spatial groups when matching wood positions are pooled. Metal covers 340 grasps of one object. The [comparison](debug_results/attention/comparison.json) includes equal-grasp results and descriptive intervals from resampling XY groups. Overlapping windows are correlated.
- Two automated tests check exact persistence at initialisation, input shape, chunking, channel sharing, offsets, future-frame exclusion and gradients through query, key and value. The training check reduced loss on two challenging training windows by over 90% and verified checkpoint resumption. These windows serve only as diagnostics.

## Use the model

The [compact weights](models/transformer_B.npz) contain the fitted scaler and PyTorch parameters. Inference needs NumPy and PyTorch. Provide one grasp in raw sensor-1 taxel-major XYZ order. A batch shaped (N, 30, 72) also works.

```python
from transformer_forecast import load_forecaster

predict = load_forecaster()
future = predict(history[-30:])  # raw measurements, shape (10, 72)
```

## Reproduce

Use a separate checkout with the [data and dependencies](RUNS.md#reproduction). Run the audit first. Move the checked-in debug_results/attention directory aside to avoid overwriting recorded work. Keep debug_results/shared_B for comparison. Run on a CUDA GPU with PyTorch 2.8.0. The deadline checks training only. Release any paid resources separately.

```bash
export STOP_AT=$(($(date +%s)+9000))
bash train_attention.sh && python attention_eval.py
python transformer_report.py
python transformer_forecast.py
```

[Epoch logs](debug_results/attention/curve.jsonl) · [Validation](debug_results/attention/val.json) · [Ablations](debug_results/attention/ablation.json) · [Positions](debug_results/attention/refit/A.json) · [Metal bar](debug_results/attention/refit/B.json)

## Execution

A single RTX 5090 ran PyTorch 2.8.0 with CUDA 12.8. Selection took 462 seconds, including full-split evaluation. The 30 training passes averaged 12.3 seconds each. The separate 28-epoch refit used 569,888 windows per epoch. The entire rental lasted approximately 15.6 minutes at $1.39 per hour, or about $0.36 including temporary storage before rounding. The final charge was pending at teardown. All 22 downloaded files passed SHA-256 verification. The exported model reproduced 335 GPU example forecasts locally within 0.004 raw sensor units. Raw data, intermediate predictions and optimiser checkpoints stay out of Git.
