# Physical context and multi-scale change prediction

The default combined arm uses the 30 → 50 robust Channel Transformer recipe.
Its 72 tactile queries can also attend to one shared key/value token projected
by an 8 → 48 → 48 GELU network. No object ID, slip label or future reading
goes into the model. Mass and size can still act as proxies for object identity.
Keep the tactile-only baseline for this reason.

Use the nominal grams and height, length and width in mm from
[Table 1](https://doi.org/10.1038/s44182-025-00055-y). Divide each by 100.
Append manifest x/length, y/height, sin(angle) and cos(angle) after converting
degrees to radians. These are scaled initial grasp coordinates in the original
pose convention. They do not track motion or measure offset from the centre of
mass. Each trial uses one pose. All wooden surfaces share the same dimensions
and mass. For inference call ChannelTransformer(physics=True) with standardised
histories [B,30,72] and a float32 tensor of features(row) vectors [B,8] on
the same device. Load the selected checkpoint and its tactile mean and SD.

Keep MSE + 0.12 Smooth L1 (beta 0.04). Add weighted MSE on changes over
1, 5 and 10 frames with weights 0.3, 0.2 and 0.1. Prepend the last observed
reading to predictions and targets. For each lag multiply by training
persistence MSE divided by training mean squared change at that lag (floor
1e-8). This equalises the terms at persistence before applying weights.
The existing validation criterion, jitter, schedule and seeds stay fixed.

## Commands

Use the same prepared data and Runpod environment as the
[transfer study](transfer_results/reproduce.md). Set STOP_AT to the approved
Unix cutoff. Training defaults to combined across seeds 42, 43 and 44.
For a matched comparison use the commands below with all arms.

```sh
python -m unittest test_transfer_channel test_grasp_context
python grasp_study.py train --arms baseline context loss combined
python grasp_study.py score --arms baseline context loss combined
```

The context and loss arms change one factor each. The score command verifies
all requested checkpoints before scoring. Each grasp_results/<arm>_<seed>/
contains separate positions.json and tape.json scores. Compare full MSE,
frame 50 MSE and frame-to-frame change MSE at leads 11–50. Check pooled
change cosine and RMS ratio together. More motion alone can mean more noise.
The two tests have been examined in previous experiments. Metal remains excluded.
