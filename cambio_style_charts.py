"""Plot frozen Cambio styles and specific paired tactical experiments."""

import argparse
import json
from pathlib import Path
from textwrap import fill

from cambio_charts import BLUE, GRID, INK, MUTED, ORANGE, PAPER, TEAL, layout, panel, read_rows
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np


STYLE_LABELS = {
    "baseline": "Original baseline",
    "cautious": "Cautious control",
    "champion": "Evolved champion",
    "runner-up": "Evolved runner-up",
    "champion with baseline calling": "Champion + original calling",
    "champion with baseline play": "Champion + original play",
}


def compare_evolution(directory):
    rows = read_rows(directory / "holdout_summary.csv")
    generations = read_rows(directory / "generations.csv")
    groups = list(dict.fromkeys(r["table"] for r in rows))
    styles = [name for name in STYLE_LABELS if any(r["policy"] == name for r in rows)]
    finalists = json.loads((directory / "finalists.json").read_text(encoding="utf-8"))
    if "runner-up" in styles and all(finalists[0][key] == finalists[1][key]
                                    for key in finalists[0] if key != "name"):
        styles.remove("runner-up")
    data = {(r["table"], r["policy"]): r for r in rows}
    n = int(rows[0]["n"])
    gens = len({r["generation"] for r in generations})
    fig, (wins, effects) = layout(
        "Which play styles survive a change of opponents?",
        f"Strategies selected over {gens} generations, then replayed on {n:,} fresh matched seeds per table",
        "Left compares full strategies on three tables. Right swaps one decision at a time on a separate 500-seed mixed table.\n"
        "Intervals are paired 95% bootstrap intervals. The right-hand reference is the intact evolved champion.",
    )
    panel(wins, "Full-game win rate by lobby", "Games won")
    panel(effects, "What happens when a trait reverts?", xlabel="Win-rate change vs. champion (percentage points)")
    positions = np.arange(len(groups))
    palette = [MUTED, TEAL, BLUE, ORANGE]
    chosen = [s for s in styles if "with" not in s]
    widths = .18
    for index, (name, color) in enumerate(zip(chosen, palette)):
        xs = positions + (index - (len(chosen) - 1) / 2) * widths
        ys = [float(data[group, name]["win_rate"]) for group in groups]
        wins.bar(xs, ys, width=widths * .90, color=color, label=STYLE_LABELS[name])
    wins.set_xticks(positions, [s.capitalize() for s in groups], fontsize=9)
    wins.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    wins.axhline(.25, color=MUTED, ls="--", lw=1)
    wins.legend(loc="upper left", fontsize=8, ncol=2, frameon=False, labelcolor=MUTED)
    wins.set_ylim(0, max(float(r["win_rate"]) for r in rows) * 1.30)

    replacements = {
        "baseline call thresholds": "Calling thresholds",
        "baseline pickup cutoff": "Discard pickup",
        "baseline own-peek value": "Own peek value",
        "baseline rival-peek value": "Opponent peek value",
        "baseline late-grab cost": "Late-match caution",
    }
    swaps = {r["policy"]: r for r in read_rows(directory / "ablation_summary.csv")}
    display = [swaps[name] for name in replacements]
    effect = np.array([float(r["delta"]) * 100 for r in display])
    lo = np.array([float(r["delta_lo"]) * 100 for r in display])
    hi = np.array([float(r["delta_hi"]) * 100 for r in display])
    ys = np.arange(len(display))
    effects.errorbar(effect, ys, xerr=np.maximum(0, [effect-lo, hi-effect]), color=BLUE, marker="o",
                     ls="none", lw=1.8, capsize=4)
    effects.set_yticks(ys, replacements.values(), fontsize=8)
    effects.invert_yaxis()
    effects.axvline(0, color=MUTED, ls="--", lw=1)
    effects.grid(axis="x", color=GRID, lw=.75)
    effects.grid(axis="y", visible=False)
    fig.subplots_adjust(wspace=.48)
    return fig


TACTIC_LABELS = {
    "red_king_pickup": "Take a visible red King",
    "peek_or_dump": "Use a peek instead of replacing a high card",
    "late_match": "Play a third-or-later match",
}


def compare_signal(path):
    signal = json.loads(path.read_text(encoding="utf-8"))["all"]
    scenarios = ("call_baseline", "call_strong_hand", "call_known_rule")
    labels = ["Ordinary\nopponents", "Infer strong\nhand", "Infer both\nKing slots"]
    data = [signal[s] for s in scenarios]
    fig, (failures, margins) = layout(
        "The tell behind a turn-one Cambio",
        f"{data[0]['n']:,} matched opening deals with both red Kings in the starter’s two peek slots",
        "Failure is the share of all immediate calls that took the +10. Margin is the best opponent’s score minus the opener’s.\n"
        "Margin differences compare the same deal against waiting. Intervals are paired 95% bootstrap intervals.",
    )
    panel(failures, "Failed immediate calls", "Share of opening calls")
    x = np.arange(len(data))
    heights = [r["immediate_fail"] / r["n"] for r in data]
    bars = failures.bar(x, heights, color=[BLUE, TEAL, ORANGE], width=.56)
    failures.bar_label(bars, [f"{h:.1%}" for h in heights], padding=5, color=INK)
    failures.set_ylim(0, max(heights)*1.26)
    failures.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    failures.set_xticks(x, labels)
    panel(margins, "Round margin gained by calling now", "Change in margin versus waiting")
    gain = np.array([r["margin_vs_wait"] for r in data])
    low, high = np.asarray([r["margin_vs_wait_ci"] for r in data]).T
    margins.errorbar(x, gain, yerr=np.maximum(0, [gain-low, high-gain]), color=BLUE, marker="o",
                     ls="none", lw=1.8, capsize=4)
    margins.axhline(0, color=MUTED, lw=1, ls="--")
    margins.set_xticks(x, labels)
    return fig


def compare_tactics(summary_path):
    rows = read_rows(summary_path)
    groups = list(dict.fromkeys(r["tactic"] for r in rows))
    overall = [next(r for r in rows if r["tactic"] == key) for key in groups]
    fig, (score, margins) = layout(
        "Three decisions at the same table state",
        "Each pair of simulated continuations starts at the same legal decision with the same unseen cards.",
        "Both scales are changes in points for doing the action rather than taking its specified alternative. Lower is better.\n"
        "Whiskers show paired 95% bootstrap intervals. These are conditional round outcomes, alongside the full-game tournament.",
    )
    for ax, key, title in [
        (score, "score", "Effect on your round score"),
        (margins, "margin", "Effect on your margin vs. the best rival"),
    ]:
        panel(ax, title, xlabel="Change in points")
        delta = np.array([float(r[key+"_delta"]) for r in overall])
        lo = np.array([float(r[key+"_low"]) for r in overall])
        hi = np.array([float(r[key+"_high"]) for r in overall])
        y = np.arange(len(overall))
        for i, x in enumerate(delta):
            color = TEAL if x < 0 else ORANGE
            ax.errorbar(x, y[i], xerr=[[max(0, x-lo[i])], [max(0, hi[i]-x)]], color=color,
                        marker="o", ls="none", lw=1.8, capsize=4)
        ax.axvline(0, color=MUTED, ls="--", lw=1)
        ax.set_yticks(y, [fill(TACTIC_LABELS.get(r["tactic"],r["option_a"]), 21) for r in overall],
                      fontsize=8)
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID, lw=.75)
        ax.grid(axis="y", visible=False)
    fig.subplots_adjust(left=.17, wspace=.63)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("cambio_style_results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("evolved-styles", compare_evolution, Path("cambio_evolution"), Path("cambio_evolution/ablation_summary.csv")),
        ("two-red-kings", compare_signal, Path("cambio_signal_results/signal_summary.json"), Path("cambio_signal_results/signal_summary.json")),
        ("paired-tactics", compare_tactics, Path("cambio_tactics_results/summary.csv"), Path("cambio_tactics_results/summary.csv")),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figures = [(name, render(path)) for name, render, path, check in jobs if check.exists()]
    if not figures:
        return
    with PdfPages(args.output / "cambio-strategy-figures.pdf") as report:
        for name, fig in figures:
            fig.savefig(args.output / f"{name}.png", dpi=160, facecolor=PAPER)
            report.savefig(fig, facecolor=PAPER)
            plt.close(fig)


if __name__ == "__main__":
    main()
