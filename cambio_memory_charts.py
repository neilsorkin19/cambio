"""Visualize memory-retention experiments from memory_summary.csv."""

import argparse
from pathlib import Path

from cambio_charts import BLUE, MUTED, ORANGE, PAPER, TEAL, layout, panel, read_rows
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np


def group(rows, condition):
    return sorted(
        (row for row in rows if row["condition"] == condition),
        key=lambda row: float(row["p"]),
    )


def values(rows, key):
    return np.asarray([float(row[key]) for row in rows])


def setup_percent_ticks(ax, points):
    ax.set_xticks(points)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def line(ax, rows, metric, color, label=None):
    ax.plot(values(rows, "p"), values(rows, metric), color=color, marker="o", lw=2.25,
            markersize=5.5, label=label)


def advantage(equal, weaker, reverse):
    baseline = equal[-1]
    focal = weaker + [baseline]
    p = values(focal, "p")
    fig, (wins, mechanism) = layout(
        "The competitive cost of forgetting",
        f"Four players, zero reaction delay, and {int(baseline['games']):,} matched seeds per setting",
        "Error bars are 95% game-bootstrap intervals. The dashed line is the 25% symmetric reference.\n"
        "At 100% retention all seats have perfect recall. Knowledge is measured just before the focal player draws.",
    )
    panel(wins, "One player versus three with perfect memory",
          "Focal player’s full-game win rate", "Focal player’s retention per card per table turn")
    win = values(focal, "win_rate")
    error = [win - values(focal, "win_low"), values(focal, "win_high") - win]
    wins.errorbar(p, win, yerr=np.maximum(0, error), color=BLUE, marker="o",
                  markersize=6, linewidth=1.8, capsize=4)
    wins.axhline(.25, color=MUTED, ls="--", lw=1)
    wins.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    wins.set_ylim(0, max(.33, values(focal, "win_high").max() + .035))
    setup_percent_ticks(wins, p)
    wins.text(.02, .98, f"Reverse matchup\nOne perfect player versus three at 90%: {float(reverse['win_rate']):.1%} wins",
              transform=wins.transAxes, va="top", color=MUTED, fontsize=9,
              bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 2.5})
    panel(mechanism, "What the focal player still knows",
          "Share of own occupied slots remembered", "Retention per card per table turn")
    line(mechanism, equal, "known_own_share", TEAL, "All four have the same memory")
    line(mechanism, focal, "known_own_share", BLUE, "One player versus three perfect")
    mechanism.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    setup_percent_ticks(mechanism, p)
    mechanism.set_ylim(0, max(.6, values(equal, "known_own_share").max() + .1))
    mechanism.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=MUTED)
    return fig


def scoring(equal):
    fig, (scores, pace) = layout(
        "When the whole table forgets",
        "The four players use the same memory setting and the same strategy.",
        "Round scores include failed-Cambio penalties. An individual turn is one draw anywhere at the table.\n"
        "Matches include all players and are normalized by the total number of turns.",
    )
    p = values(equal, "p")
    panel(scores, "Scores and spread", "Points per player per round", "Retention per card per table turn")
    line(scores, equal, "mean_round_score", BLUE, "Mean round score")
    line(scores, equal, "round_score_sd", TEAL, "Round score standard deviation")
    scores.set_ylim(0, values(equal, "mean_round_score").max() + 3)
    scores.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=MUTED)
    setup_percent_ticks(scores, p)
    panel(pace, "Longer rounds, fewer matches per turn", "Turns per round", "Retention per card per table turn")
    line(pace, equal, "round_turns", BLUE, "Turns per round")
    match = pace.twinx()
    match.spines[["top", "right", "bottom", "left"]].set_visible(False)
    match.tick_params(colors=TEAL, length=0)
    match.grid(False)
    match.set_ylabel("Matches per 100 turns", color=TEAL)
    line(match, equal, "match_per_100_turns", TEAL, "Matches per 100 turns")
    pace.set_ylim(0, values(equal, "round_turns").max() * 1.27)
    match.set_ylim(0, values(equal, "match_per_100_turns").max() * 1.35)
    setup_percent_ticks(pace, p)
    handles = pace.get_legend_handles_labels()[0] + match.get_legend_handles_labels()[0]
    pace.legend(handles=handles, loc="upper center", frameon=False, fontsize=9, labelcolor=MUTED)
    return fig


def diagnostics(equal):
    fig, (opens, calls) = layout(
        "What survives beyond the first peek",
        "Equal-memory tables under the original calling policy",
        "Opening groups are based on the two privately peeked cards in round one. Round-lowest includes ties.\n"
        "Failed-call rates exclude canceled calls. The fallback calls at turn 60 when no call is active.",
    )
    p = values(equal, "p")
    panel(opens, "Opening-card signal", "Lowest in round one", "Retention per card per table turn")
    line(opens, equal, "small_open_round_low", TEAL, "Known opening worth ≤4")
    line(opens, equal, "large_open_round_low", BLUE, "Known opening worth ≥20")
    opens.set_ylim(0, max(.55, values(equal, "small_open_round_low").max() + .06))
    opens.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    opens.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=MUTED)
    setup_percent_ticks(opens, p)
    panel(calls, "Cambio and the fallback", "Share of calls", "Retention per card per table turn")
    line(calls, equal, "failed_call_rate", ORANGE, "Failed calls")
    line(calls, equal, "forced_call_rate", BLUE, "Turn-60 fallback calls")
    calls.set_ylim(0, max(.48, values(equal, "failed_call_rate").max() + .08))
    calls.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    calls.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=MUTED)
    setup_percent_ticks(calls, p)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("cambio_memory_results"))
    options = parser.parse_args()
    rows = read_rows(options.directory / "memory_summary.csv")
    equal = group(rows, "equal")
    weaker = group(rows, "one_weaker")
    reverse = group(rows, "one_perfect")[0]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    with PdfPages(options.directory / "cambio-memory-figures.pdf") as pdf:
        figures = [
            ("memory-advantage", advantage(equal, weaker, reverse)),
            ("memory-scoring", scoring(equal)),
            ("memory-openings-calls", diagnostics(equal)),
        ]
        for name, figure in figures:
            figure.savefig(options.directory / f"{name}.png", dpi=170, facecolor=PAPER)
            pdf.savefig(figure, facecolor=PAPER)
            plt.close(figure)


if __name__ == "__main__":
    main()
