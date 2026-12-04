"""Render the exploratory pitch-context comparison; outputs remain under data/."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, default=Path("data/processed/replay-context-evaluation.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/processed/pitch-context-comparison.png")
    )
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    test = report["test"]
    names = ["Count + side", "+ Previous family"]
    colors = ["#21568a", "#a55039"]
    keys = ["count_side", "previous_family"]
    gain = [100 * (test[k]["accuracy"] - test["arsenal"]["accuracy"]) for k in keys]
    coverage = [100 * test[k]["coverage"]["20"] for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for axis, values, title, unit, maximum in [
        (axes[0], gain, "Accuracy gain over pitcher + side arsenal", "Percentage points", 2),
        (
            axes[1],
            coverage,
            "Pitches with ≥20 matching earlier observations",
            "Share of August test pitches (%)",
            100,
        ),
    ]:
        bars = axis.bar(names, values, color=colors, width=0.6)
        axis.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=4)
        axis.set(title=title, ylabel=unit, ylim=(0, maximum))
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle(
        f"Historical pitch-context experiment · August 2026 · {report['test_pitches']:,} pitches",
        fontsize=13,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    print(args.output)


if __name__ == "__main__":
    main()
