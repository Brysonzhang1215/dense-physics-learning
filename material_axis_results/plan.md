# Transfer protocol for issue 4

Use a new 30→30 T1 + T3 fit. The old mixed-object checkpoints saw duct tape. The material checkpoint used the independent Transformer. Neither is eligible.

- Recreate the frozen material split using seed 42. Hold out the original ten XY groups across wood and paper. Never train or select on tape, metal, the two cans or the brush.
- Choose four of the remaining 37 XY groups by NumPy seed 43 from sorted XY pairs. Hold out all angles, repetitions and both surfaces at those four locations. Fit from scratch using seed 42. Over 20 epochs choose the earliest minimum aggregate validation MSE among epochs 1–20.
- Reset weights and optimiser to seed 42 and fit for exactly that duration on all 37 allowed XY groups. Recompute the channel scaler from only that training pool. This ensures every tape pose in the material-only test has a matching training position and angle.
- Freeze one final checkpoint, scaler and 0.1 training SD per-channel proxy before any test inference. Nominal frame spacing is 10 ms. For each condition choose windows nearest the median and 95th percentile of RMS future change from the last observation across all 30 × 72 targets. Show the channel with the largest RMS change in the selected window. Use manifest order and lowest channel number to break ties.
- Evaluate all eligible within-trial windows. Plot wood and baking paper separately at new XY, tape at familiar poses, and metal as an unseen object and material. Exclude tape at new positions. No result-dependent refits or trajectory selection.
