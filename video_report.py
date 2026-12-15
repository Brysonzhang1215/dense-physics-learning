"""Rebuild the independent position and tape reports from the scored forecasts."""

import csv
import json
from video_examples import EXAMPLES

from video_train import ROOT, SEEDS
from video_plots import LABELS, OBJECTS

MODELS = ("video", "t13", "persistence")
GROUPS = ("low", "typical", "high")


def csv_rows(name, c=None):
    with (ROOT / (name + ".csv")).open() as f:
        return [r for r in csv.DictReader(f) if c is None or r["condition"] == c]


def measure(value, digits=6, pct=False):
    if value["mean"] is None:
        return "undefined"
    suff = "%" if pct else ""
    s = f"{value['mean']:.{digits}f}{suff}"
    if value["sd"] is not None:
        s += f" ± {value['sd']:.{digits}f}{suff}"
    return s


def label(delta):
    if delta == 0:
        return "Tie"
    return "Joint Transformer" if delta < 0 else "T1 + T3"


def verdict(c, d):
    first, second = d["delta_mse"]["mean"], d["delta_mse50"]["mean"]
    if first == 0:
        return "The two models tied on mean squared error across all 50 frames."
    other = "t13" if first < 0 else "video"
    change = 100 * abs(first) / d[other]["mse"]["mean"]
    seeds = [
        row["seed"]
        for row in csv_rows("paired", c)
        if float(row["delta_mse"]) * first > 0
    ]
    at50 = (
        "At frame 50 the result was a tie."
        if second == 0
        else f"At frame 50, {label(second)} had the lower mean error."
    )
    return (
        f"**{label(first)} had {change:.1f}% lower MSE than {LABELS[other]}** "
        f"across all 50 frames. {at50} "
        f"{label(first)} won overall on {len(seeds)} of {len(SEEDS)} seeds "
        f"({', '.join(seeds)})."
    )


def accuracy_table(d, key):
    out = ["| Predictor | All leads | Frame 50 |", "|---|---:|---:|"]
    for k in MODELS:
        out.append(
            f"| {LABELS[k]} | {measure(d[k][key], 2, True)} | {measure(d[k][key + '50'], 2, True)} |"
        )
    return "\n".join(out)


def paired_table(c, d):
    out = [
        "| Seed | Joint MSE | T1 + T3 MSE | Difference | Joint at 50 | T1 + T3 at 50 | Difference at 50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    values = {
        (int(r["seed"]), r["model"]): r for r in csv_rows("metrics", c) if r["seed"]
    }
    deltas = {int(r["seed"]): r for r in csv_rows("paired", c)}
    for seed in SEEDS:
        cells = [str(seed)]
        for k in ("mse", "mse50"):
            cells.extend(f"{float(values[seed, model][k]):.6f}" for model in MODELS[:2])
            cells.append(f"{float(deltas[seed]['delta_' + k]):+.6f}")
        out.append("| " + " | ".join(cells) + " |")
    cells = ["Mean ± SD"]
    for k in ("mse", "mse50"):
        cells.extend(measure(d[model][k]) for model in MODELS[:2])
        cells.append(measure(d["delta_" + k]))
    out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def object_table(c):
    """Keep position failures on smaller groups visible in the five-object report."""
    cells = {}
    for row in csv_rows("trials", c):
        obj = row["trial"].split("/")[1]
        v = cells.setdefault(obj, dict(n=0, video=0, t13=0, persistence=0))
        n = int(row["windows"])
        v["n"] += n
        for k in MODELS:
            v[k] += n * float(row[k + "_mse"])
    out = [
        "### Error by object",
        "",
        "Each object’s MSE uses all its test windows, with equal weight for each seed.",
        "",
        "| Object | Windows | Joint | T1 + T3 | Persistence |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in cells.items():
        out.append(
            "| "
            + OBJECTS[k]
            + f" | {v['n']:,} | "
            + " | ".join(f"{v[model] / v['n']:.6f}" for model in MODELS)
            + " |"
        )
    return "\n".join(out)


def failures(c):
    rows = csv_rows("trials", c)
    # These are explicitly post-score diagnostics. Never change the examples.
    losses = [r for r in rows if float(r["video_mse"]) > float(r["t13_mse"])]
    both = [
        r
        for r in rows
        if min(float(r["video_mse"]), float(r["t13_mse"])) > float(r["persistence_mse"])
    ]
    out = [
        f"The joint model had higher error than T1 + T3 on {len(losses)} of {len(rows)} grasps. Both models lost to persistence on {len(both)}. These trial-level diagnostics use the mean MSE across seeds. The gallery was frozen independently of these errors."
    ]
    if losses:
        row = max(losses, key=lambda r: float(r["delta_mse"]))
        out.append(
            f"The largest joint-model loss relative to T1 + T3 occurred on `{row['trial']}`. MSE was {float(row['video_mse']):.6f} for the joint model, {float(row['t13_mse']):.6f} for T1 + T3 and {float(row['persistence_mse']):.6f} for persistence."
        )
    if both:
        r = max(
            both,
            key=lambda r: (
                min(float(r["video_mse"]), float(r["t13_mse"]))
                - float(r["persistence_mse"])
            ),
        )
        out.append(
            f"On `{r['trial']}`, even the better of the two models scored {min(float(r['video_mse']), float(r['t13_mse'])):.6f} versus {float(r['persistence_mse']):.6f} for persistence."
        )
    return "\n\n".join(out)


def example_notes():
    """Highlight individual axes without changing the frozen example sample."""
    # Interpretations below belong only to the original seed-42 forecasts.
    if not any(
        row["name"] == "video_42"
        and row["sha256"]
        == "991b0797d758024822a4c0e30745842714fac5a7181ad527bf3d09102a8614e0"
        for row in csv_rows("compute")
    ):
        return {}
    messages = {
        "A08": (
            "Z",
            "The joint forecast follows the rise in Z while T1 + T3 predicts a fall. Both miss the fall in X.",
        ),
        "A10": (
            "Z",
            "Z drops by 12,688 counts after the forecast boundary. Both models stay within 125 counts of the last observation at frame 50.",
        ),
        "A12": (
            "Z",
            "Both models predict too large a drop in Z. Repeating the last reading is closer here.",
        ),
        "B02": (
            "Z",
            "The observed Z trace is nearly flat at the boundary. Both models miss most of the subsequent 2,870-count fall.",
        ),
        "B05": (
            "Z",
            "Both forecasts drift down on Z despite a small rise in the measured value.",
        ),
        "B11": (
            "Z",
            "The joint model captures much of the decline in Z. Both models miss the decline in Y.",
        ),
    }
    notes = {}
    for row in csv_rows("trajectories"):
        item = messages.get(row["id"])
        if item and row["axis"] == item[0] and row["frame"] == "50":
            notes[row["id"]] = (
                f"{item[1]} At frame 50, measured {item[0]} was {float(row['actual']):,.0f} counts. "
                f"The joint forecast was {float(row['video']):,.0f}, T1 + T3 was {float(row['t13']):,.0f} "
                f"and persistence was {float(row['persistence']):,.0f}."
            )
    return notes


def report(c, d, examples):
    notes = example_notes()
    title = "A · Unseen positions" if c == "positions" else "B · Unseen duct tape"
    population = (
        "All five training objects at 14 held-out position groups. The two wood surfaces share ten withheld coordinates. The other four groups come from the brush and both cans."
        if c == "positions"
        else "Duct tape at 35 positions. Every test position and angle was seen together on both wood training surfaces. No tape or metal entered training or validation. Tape at held-out or validation coordinates was excluded."
    )
    out = [
        f"# {title} · 30→50",
        verdict(c, d),
        f"{population} This report covers {d['windows']:,} windows from {d['trials']} grasps. Median elapsed time at lead 50 was {d['median_ms50']:.2f} ms.",
        "[Low change](#low-change) · [Typical change](#typical-change) · [High change](#high-change) · [Lead curves](#lead-curves) · [Paired errors](#paired-errors) · [Failure cases](#failure-cases) · [Methods](../../VIDEO.md)",
        "## Paired trajectories",
        "Each chart shows one taxel in original sensor counts. X, Y and Z have separate scales. Both model traces use seed 42 and the same 30 observed frames. Frame zero is the last observation. The next 50 readings are held out. Windows were selected by observed change alone, before comparing forecasts. The start index is zero-based within a grasp.",
    ]
    for g in GROUPS:
        out.append("### " + g.title() + " change")
        items = [e for e in examples if e["condition"] == c and e["group"] == g]
        for e in items:
            prior = " · Repeated from #4" if e["previous"] else ""
            out.append(
                f"**{e['id']} · {OBJECTS[e['object']]} · ({e['x']}, {e['y']}) · Taxel {e['taxel']}{prior}**"
            )
            out.append(
                f"![{e['id']} {g} observed change on {OBJECTS[e['object']]}, taxel {e['taxel']} in sensor counts]({e['id']}.png)"
            )
            if e["id"] in notes:
                out.append(notes[e["id"]])
    out.extend(
        [
            "## Lead curves",
            "The curves show the mean across seeds 42, 43 and 44. Accuracy counts individual readings within the threshold. Skill is the percentage reduction in MSE relative to repeating the last observation. Negative values mean the predictor lost to persistence. Tables show the mean and sample SD across seeds, with a single value for deterministic persistence.",
            "![Accuracy at the 0.05 training SD tolerance](accuracy.png)",
            "![Prediction skill relative to last-reading persistence](skill.png)",
            "Undefined skill at leads " + ", ".join(map(str, d["undefined"])) + "."
            if d["undefined"]
            else "Persistence MSE was positive at all 50 leads.",
            "### Primary accuracy · ±0.05 training SD",
            accuracy_table(d, "accuracy_005_pct"),
            "### Reference accuracy · ±0.10 training SD",
            "The reference table uses the same predictions with the original tolerance from [issue #4](../../MATERIAL_AXIS.md). The original seed-42 results can be compared directly in the [per-seed table](../metrics.csv).",
            accuracy_table(d, "accuracy_010_pct"),
            "## Paired errors",
            "MSE is in squared training SD units. Differences are joint minus T1 + T3 on identical windows. Negative values favour the joint model. SD is the sample standard deviation across three seeds, including for the paired differences.",
            paired_table(c, d),
            f"Persistence MSE was {d['persistence']['mse']['mean']:.6f} overall and {d['persistence']['mse50']['mean']:.6f} at frame 50.",
            "| Predictor | Overall skill | Skill at frame 50 | Grasps beating persistence |\n|---|---:|---:|---:|\n"
            + "\n".join(
                f"| {LABELS[k]} | {measure(d[k]['skill_pct'], 2, True)} | {measure(d[k]['skill_pct50'], 2, True)} | {d['wins'][k]}/{d['trials']} |"
                for k in MODELS[:2]
            ),
            *([object_table(c)] if c == "positions" else []),
            "## Failure cases",
            failures(c),
            "[Trial scores](../trials.csv) · [All leads by seed](../leads_by_seed.csv) · [Examples](../examples.json) · [Trajectory readings](../trajectories.csv) · [Parameter counts and cost](../../VIDEO.md#compute)",
        ]
    )
    (ROOT / c / "README.md").write_text("\n\n".join(out) + "\n")


def compute():
    out = [
        "| Model | Seed | Parameters | Selected / run epochs | Updates | Validation MSE | Fit minutes | Windows/s | Device |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in csv_rows("compute"):
        k, s = row["name"].split("_")
        out.append(
            f"| {LABELS[k]} | {s} | {int(row['params']):,} | {row['epoch']} / {row['epochs']} | {int(row['updates']):,} | {float(row['validation_mse']):.6f} | {float(row['seconds']) / 60:.1f} | {float(row['windows_per_s']):,.0f} | {row['device']} |"
        )
    return "\n".join(out)


def main():
    summary = json.loads((ROOT / "summary.json").read_text())
    examples = json.loads(EXAMPLES.read_text())
    for c in ("positions", "tape"):
        report(c, summary[c], examples)


if __name__ == "__main__":
    main()
