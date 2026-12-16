"""Matched capacity studies. Training runs on Runpod only."""

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import torch

from axis_weights import load_selection
from grasp_context import context_table
from grasp_study import evaluate
from run import check, write
from transfer_train import budget, fit, metrics, read, validation_masks
from video_train import SEEDS, preflight, save
from width_study import TOTAL, evaluate_saved, model, verify


@dataclass(frozen=True)
class CapacityStudy:
    root: Path
    width: int
    params: int
    recipes: dict

    def prepare(self):
        return preflight()

    def folder(self, recipe, seed):
        return self.root / f"{recipe}_{seed}"

    def validate(self, recipe, seed, meta, mu, sd, base):
        out = self.folder(recipe, seed)
        ck, selection = verify(
            self.width, seed, meta, mu, sd, base, out=out, recipe=self.recipes[recipe]
        )
        last = load_selection(out / "final.npz")
        cfg = ck["config"]
        check(
            cfg["params"] == self.params
            and cfg["lr"] == self.recipes[recipe]["peak_lr"]
            and cfg == last["config"]
            and last["epoch"] == TOTAL,
            "wrong model or schedule",
        )
        for snapshot in (ck, last):
            torch.testing.assert_close(snapshot["mean"], mu.cpu())
            torch.testing.assert_close(snapshot["sd"], sd.cpu())
            model(snapshot, "cpu")
        check(
            read(out / "final_train.json")["windows"]
            == meta["counts"]["train"]["windows"],
            "missing training windows",
        )
        return ck, selection

    def train(self):
        check(
            os.getenv("RUNPOD_POD_ID") and torch.cuda.is_available(),
            "Runpod GPU required",
        )
        budget()
        prepared = self.prepare()
        rows, meta, data, mu, sd, ids, val = prepared
        _, masks = validation_masks(rows, data.device)
        base = metrics(None, data, val, sd, masks)
        ctx = context_table(rows, data, {"train", "val"})
        self.root.mkdir(exist_ok=True)
        check(not (self.root / "frozen.json").exists(), "already frozen")
        write(self.root / "validation_persistence.json", base)
        for recipe, options in self.recipes.items():
            for seed in SEEDS:
                out = self.folder(recipe, seed)
                if out.exists():
                    self.validate(recipe, seed, meta, mu, sd, base)
                    continue
                print("START", out.name, flush=True)
                net = fit(
                    "robust",
                    seed,
                    prepared,
                    base,
                    context=ctx,
                    output=out,
                    width=self.width,
                    early_stop=False,
                    recipe=options,
                )
                budget()
                save(out / "final.npz", net, read(out / "config.json"), TOTAL, mu, sd)
                result = evaluate(net, data, ids, ctx)
                write(out / "final_train.json", result)
                print(out.name, "full train, final step", result["mse"], flush=True)
                del net

    def lock(self, meta, mu, sd, *, create=False):
        base = read(self.root / "validation_persistence.json")
        saved, runs = {}, {}
        for recipe in self.recipes:
            for seed in SEEDS:
                key = self.folder(recipe, seed).name
                saved[recipe, seed], runs[key] = self.validate(
                    recipe, seed, meta, mu, sd, base
                )
        scores = {
            recipe: mean(runs[self.folder(recipe, s).name]["score"] for s in SEEDS)
            for recipe in self.recipes
        }
        record = dict(
            split=meta["roles_sha256"],
            runs=runs,
            recipes=list(self.recipes),
            validation_scores=scores,
            selected_recipe=min(scores, key=scores.get),
        )
        path = self.root / "frozen.json"
        if create and not path.exists():
            write(path, record)
        check(read(path) == record, "changed selection")
        return saved, record

    @torch.inference_mode()
    def score(self):
        rows, meta, data, mu, sd, _, val = self.prepare()
        saved, record = self.lock(meta, mu, sd, create=True)
        print(
            "Frozen",
            len(saved),
            "checkpoints. Selected",
            record["selected_recipe"],
            flush=True,
        )
        evaluate_saved(rows, data, val, sd, saved, record, self.folder)

    def cli(self, description):
        parser = argparse.ArgumentParser(description=description)
        parser.add_argument("action", choices=("train", "score"))
        args = parser.parse_args()
        (self.train if args.action == "train" else self.score)()
