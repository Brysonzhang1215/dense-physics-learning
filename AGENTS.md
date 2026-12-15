# Training environment

Use Runpod for every model training run in this project, including short experiments, debugging runs, fine-tuning and retraining. If Runpod is unavailable or the approved budget is insufficient, pause training and tell the user. Never fall back to training on the local Mac, CPU or GPU.

Local work may include data checks, code edits, tests that do not train a model, checkpoint inference, evaluation and plotting. Keep training separate from those steps. Treat older examples showing local training commands as historical records.
