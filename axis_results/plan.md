# Issue 3 development decisions

Recorded while the four initial seed 42 jobs were in progress. Early curves and historical validation errors were already visible. This is a development study.

- Primary score is elementwise MSE across every inner-validation window, forecast step and channel. Select the lowest score at epochs 0–30 with patience 10, keeping the earlier epoch on a tie. Keep every epoch. Also compare the same step counts.
- Repeat the independent Transformer for seeds 43 and 44. Repeat a new architecture if its best seed 42 score improves on the published 0.020019 or the new matched Transformer. Use all seeds in summaries, even if a repeat underperforms.
- Call an improvement repeatable here if it lowers the three-seed mean MSE and wins on at least two of the three paired seeds against the matched Transformer. If T1 and T3 qualify, test their combination from scratch. Inspect the interaction in MSE units, combined − T1 − T3 + baseline, for each common seed. Negative means a larger reduction than the sum of the separate absolute reductions.
- Use the eight grouped positions as paired resampling units, pooling wood variants at identical coordinates. Show 4,000 window-weighted bootstrap replicates, separate seed dispersion and win counts. For sensitivity only, recompute after removing pringlesCan/0/45, the largest contributor to the historical error. Never reselect a checkpoint on the reduced set.
- Assess T1 and T3 before any conditional expansion. Prioritise repeatability and interaction over depth or rollout changes. Stay within the approved combined hourly and total budgets.
- Leave previously scored position, object and material tests untouched. For confirmation, freeze the selected weights, scaler, baseline and forecast origins before collecting a separate batch of new XY positions with repeated grasps. Include both known objects and an entirely new material. Group identical XY settings across variants. Predeclare counts, eligibility, metrics and exclusions before data access, and score once per stratum with grouped uncertainty.

## After the seed 42 priority comparison

Both priority models beat the original on pooled validation MSE. T1 also improved on the remaining positions in aggregate. To separate information sharing from capacity, run the conditional comparisons after the priority runs, within the remaining budget. Test T2 independently at the same parameter count as T1, and T4 for additional temporal depth. Check whether a shared recurrent readout (T5) controls long-lead error after the mixing comparisons. Use the same repeat rule for each. Keep T1+T3 contingent on the three-seed comparison.
