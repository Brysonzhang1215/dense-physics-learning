# 30→50 comparison plan

Use the same 22 model and seed combinations as the 30→30 study, even when the first seed does poorly. Fit the shared MLP once at seed 42 and the independent Transformer, T1, T2, T3, T4, T5 and T1 + T3 at 42, 43 and 44. All runs start from scratch. Preserve training and split settings. Use grouped validation MSE over all 50 frames and 72 channels for checkpoint selection. Record fixed-weight epoch metrics including epoch zero. Patience 10, maximum 30 epochs.

Report all leads, frames 1–30 and 31–50, paired seeds, paired position bootstrap intervals and one group at a time. Keep the prior checks excluding the Pringles can at (0,45) or taxel 12 Y for sensitivity only, with no reselection. Replay the saved 30-frame models over the same 17,033 origins to compare the first 30 forecast steps. No holdout or material scoring. Treat the ranking as exploratory.

Use one process per GPU for consistent throughput. The only change to the tiny diagnostics is up to 4,000 steps for a 50-step synthetic ramp if the real pair fails. The original 90% overfit criterion and resume check remain. All sanity weights are discarded before training.

## Execution note

Issue #4 arrived after this queue started. From 12:10 to 12:23 UTC, the initial two-surface selection and refit shared the second card during part of transformer_42, shared_42 and t1_43. The owner replaced that request. From 12:33 to 12:53 UTC, the revised five-object 30→50 fit shared the first card during part of transformer_43 and t1_44. These jobs use separate weights, optimisers, partitions and result folders. No score from issue #4 determines a selection in this study. The label `solo` denotes the benchmark mode. Throughput for overlapping processes reflects GPU contention.
