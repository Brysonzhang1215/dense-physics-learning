# Regularization follow-up to issue #5

Keep the five-object 30→50 problem, raw input hash, all 318,303 training starts, all 14,414 validation windows and the two independent evaluation conditions. Keep the joint architecture, 129,344 trainable parameters, seeds 42–44, train-only standardization and loss. Each full training pass shuffles all eligible starts once. Keep the two issue #5 test reports unchanged.

The original three joint validation curves all bottomed at the first recorded trained epoch, then climbed while training loss fell. Train a single combined intervention across all three seeds. Add a fixed LayerNorm before the head, residual and readout dropout of 0.15, AdamW decay of 0.05, warmup to 0.0008 in 64 updates and cosine decay to 10% over three passes. For each augmented training window use one taxel permutation and one set of XYZ signs throughout both history and target. These transformations encourage sharing across positions and discourage reliance on absolute levels. They are training heuristics. They do not represent a calibrated physical sensor transformation.

Check the unmodified full validation set every 128 updates and at the budget limit. Pick the earliest minimum, including the initial persistence solution. Stop after five checks with no improvement, or three passes. Plot a fixed 8,192-window unaugmented training sample to monitor fitting. Use the full validation MSE as the primary criterion. Assess whether the selected MSE improves relative to the original joint models and whether the rise after the minimum is smaller. Also examine validation excluding the dominant channel as a diagnostic only. No channel or pose is removed from selection or scoring.

Freeze all three selections before replay on the two previously examined tests. Report paired differences, skill and both tolerance thresholds for the same windows. Compare with the original joint model and T1 + T3. Avoid tuning on these two tests.

## Additional validation diagnostic

After the first regularized seed helped on the full validation set but hurt on the remaining 71 channels, test a separate explanation for the original model's sensitivity to large levels. In the original selected networks only, clip the standardized level entering the state embedding at ±3 training SD. Do not change the persistence skip, difference branch, history RMS or targets. Use a single fixed threshold without a search. This is a validation-only sensitivity check, separate from the three training runs. The primary checkpoint rule and held-out evaluation remain unchanged.
