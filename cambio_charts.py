"""Render standalone Cambio simulation figures from the exported CSV files."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
from tempfile import gettempdir

os.environ.setdefault("MPLCONFIGDIR", str(Path(gettempdir()) / "cambio-mpl"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter

from cambio_policy import BASELINE

INK = "#172537"
MUTED = "#52647A"
GRID = "#E0E7EE"
PAPER = "#F8FAFD"
BLUE = "#275DC5"
TEAL = "#007E77"
ORANGE = "#B65522"
PALETTE = [TEAL, BLUE, ORANGE]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def number(row: dict[str, str], field: str) -> float:
    return float(row[field])


def flag(row: dict[str, str], field: str) -> bool:
    return row[field].strip().lower() in {"true", "yes", "1", "1.0"}


def layout(title: str, subtitle: str, footnote: str):
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.7), facecolor=PAPER)
    fig.subplots_adjust(left=0.075, right=0.957, top=0.75, bottom=0.217, wspace=0.36)
    fig.text(0.075, 0.933, "CAMBIO SIMULATION", color=TEAL, fontsize=10, weight="bold")
    fig.text(0.075, 0.867, title, color=INK, fontsize=25, weight="bold")
    fig.text(0.075, 0.814, subtitle, color=MUTED, fontsize=11)
    fig.text(0.075, 0.065, footnote, color=MUTED, fontsize=9, linespacing=1.45)
    for ax in axes:
        ax.set_facecolor(PAPER)
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.tick_params(length=0, colors=MUTED, pad=7)
        ax.grid(axis="y", color=GRID, linewidth=0.75)
        ax.set_axisbelow(True)
    return fig, axes


def panel(ax, title: str, ylabel: str = "", xlabel: str = ""):
    ax.set_title(title, loc="left", color=INK, fontsize=13, weight="bold", pad=12)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_xlabel(xlabel, color=MUTED, labelpad=8)


def clustered_points(groups, field: str, game_ids: list[str]) -> np.ndarray:
    """Bootstrap complete games, retaining dependence between players in a game."""
    index = {key: i for i, key in enumerate(game_ids)}
    totals = np.zeros((len(game_ids), len(groups)))
    wins = np.zeros_like(totals)
    for j, (_, rows) in enumerate(groups):
        for row in rows:
            i = index[row["game_id"]]
            totals[i, j] += 1
            wins[i, j] += flag(row, field)
    rng = np.random.default_rng(1611)
    weights = rng.multinomial(
        len(game_ids), np.full(len(game_ids), 1 / len(game_ids)), size=1500
    )
    bounds = (weights @ wins) / np.maximum(weights @ totals, 1)
    return np.column_stack(
        [wins.sum(axis=0) / totals.sum(axis=0), *np.quantile(bounds, [0.025, 0.975], axis=0)]
    )


def intervals(ax, x, points, color, label=None):
    rates, low, high = np.asarray(points).T
    ax.errorbar(
        x, rates, yerr=np.maximum(0, [rates - low, high - rates]),
        color=color, marker="o", linestyle="none", markersize=6.5,
        elinewidth=1.7, capsize=4, label=label, zorder=3,
    )


def make_scores(rounds, games):
    scores = np.array([number(row, "score") for row in rounds])
    fig, (dist, finals) = layout(
        "Round scores and final totals",
        f"Four players, perfect recall and instant reactions  |  {len(games):,} complete games",
        "Round scores include the 10-point failed-Cambio penalty. Dashed lines mark the 10th and 90th percentiles.\n"
        "Final-score boxes show the middle 50%. Whiskers mark the 10th and 90th percentiles.",
    )
    panel(dist, "Score per player per round", "Share of player-rounds", "Points scored")
    edges = np.arange(scores.min() - 0.5, scores.max() + 2, 2)
    dist.hist(scores, bins=edges, weights=np.full(scores.size, 1 / scores.size), color=BLUE, alpha=0.9)
    q10, q90 = np.quantile(scores, [0.1, 0.9])
    for q in [q10, q90]:
        dist.axvline(q, color=MUTED, ls="--", lw=1)
    dist.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    dist.text(
        0.98, 0.96, f"Median {np.median(scores):.0f}  ·  SD {np.std(scores, ddof=1):.1f}",
        transform=dist.transAxes, ha="right", va="top", color=INK, fontsize=10,
    )
    panel(finals, "Final totals by finish", "Cumulative points")
    totals = [[number(row, key) for row in games] for key in
              ["winning_total", "runner_up_total", "highest_total"]]
    boxes = finals.boxplot(
        totals, tick_labels=["Winner", "Runner-up", "Highest score"], whis=(10, 90),
        patch_artist=True, showfliers=False, widths=0.46,
        medianprops={"color": PAPER, "linewidth": 2.4},
        whiskerprops={"color": MUTED}, capprops={"color": MUTED},
    )
    for box, color in zip(boxes["boxes"], PALETTE):
        box.set_facecolor(color)
        box.set_edgecolor(color)
    finals.axhline(100, ls="--", lw=1, color=MUTED, zorder=0)
    finals.text(0.01, 100, "100 points", transform=finals.get_yaxis_transform(),
                va="top", color=MUTED, fontsize=9)
    return fig


def make_openings(rounds, games):
    first = [row for row in rounds if number(row, "round") == 1]
    ids = [row["game_id"] for row in games]
    fig, (points, features) = layout(
        "What the opening two cards tell you",
        f"Only the two privately peeked cards are used to group the {len(first):,} first-round openings.",
        "Intervals are 95% bootstrap intervals using whole games. Round-lowest counts ties.\n"
        "Feature groups overlap and reflect their point values as well as their ranks.",
    )
    groups = [(label, [row for row in first if a <= number(row, "opening_points") <= b])
              for a, b, label in [(-2, 3, "−2 to 3"), (4, 7, "4 to 7"), (8, 12, "8 to 12"),
                                  (13, 17, "13 to 17"), (18, 24, "18 to 24"), (25, 40, "25 to 40")]]
    groups = [(label, rows) for label, rows in groups if rows]
    special = [
        ("Red King", [row for row in first if flag(row, "red_king")]),
        ("Rank pair", [row for row in first if flag(row, "pair")]),
        ("Black King", [row for row in first if flag(row, "black_king")]),
        ("All openings", first),
    ]
    for ax, title, groups_here in [(points, "By known opening points", groups),
                                   (features, "By opening feature", special)]:
        panel(ax, title, "Share of openings")
        groups_here = [(label, rows) for label, rows in groups_here if rows]
        x = np.arange(len(groups_here))
        for i, (key, color, label) in enumerate([
            ("round_lowest", TEAL, "Lowest in round one"), ("game_win", BLUE, "Won full game"),
        ]):
            intervals(ax, x + (i - 0.5) * 0.19, clustered_points(groups_here, key, ids), color, label)
        ax.set_xticks(x, [f"{label}\nn={len(rows):,}" for label, rows in groups_here], fontsize=8.7)
        ax.set_ylim(0, 0.60)
        ax.axhline(0.25, color=MUTED, ls="--", lw=0.85, alpha=0.65)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    handles, labels = points.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.958, 0.115), frameon=False,
               ncol=2, fontsize=9, labelcolor=MUTED)
    return fig


def make_calls(calls, policies, games):
    paired = bool(policies and all(policies[0].get(k) for k in ["delta_pp", "delta_low", "delta_high"]))
    policy_note = (
        "Policy differences use matched seeds, with one player changing strategy against three baseline opponents."
        if paired else "Policy outcomes depend on the opponents and choices coded in this simulation."
    )
    fig, (observed, sweep) = layout(
        "When is a Cambio call worth it?",
        "Observed outcomes for the baseline caller alongside head-to-head alternatives.",
        "The left panel excludes canceled and forced calls, and intervals resample whole games.\n"
        f"Intervals are 95%. {policy_note}",
    )
    panel(observed, "Failed calls by estimated hand score", "Share receiving +10", "Caller’s estimated points")
    eligible = [
        {**row, "failed": str(row["status"].strip().lower() == "fail")} for row in calls
        if row["status"].strip().lower() in {"success", "fail"}
        and number(row, "turn") < BASELINE.force_call_turn
    ]
    cutoffs = [(-math.inf, 0, "≤0"), (0, 3, ">0 to 3"), (3, 6, ">3 to 6"), (6, 9, ">6 to 9"),
               (9, math.inf, ">9")]
    groups = [(label, [row for row in eligible if a < number(row, "own_estimate") <= b])
              for a, b, label in cutoffs]
    groups = [(label, rows) for label, rows in groups if rows]
    if groups:
        x = np.arange(len(groups))
        intervals(observed, x, clustered_points(groups, "failed", [row["game_id"] for row in games]), ORANGE)
        observed.set_xticks(x, [f"{label}\nn={len(rows):,}" for label, rows in groups], fontsize=8.7)
    observed.set_ylim(0, 1.02)
    observed.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    panel(sweep, "Effect of changing call policy" if paired else "Full-game win rate by call policy",
          xlabel="Change in win rate (percentage points)" if paired else "",
          ylabel="" if paired else "Share of games won")
    if policies:
        x = np.arange(len(policies))
        names = {"baseline": "Baseline", "early": "Early", "cautious": "Cautious",
                 "score_only": "Score-only", "score-only": "Score-only"}
        labels = [names.get(row["policy"], row["policy"].replace("_", " ")) for row in policies]
        if paired:
            delta, low, high = np.array(
                [[number(row, key) for key in ["delta_pp", "delta_low", "delta_high"]] for row in policies]
            ).T
            sweep.errorbar(
                delta, x, xerr=np.maximum(0, [delta - low, high - delta]), color=BLUE,
                marker="o", linestyle="none", markersize=6.5, elinewidth=1.7, capsize=4,
            )
            sweep.set_yticks(
                x, [f"{label}  ({number(row, 'win_rate'):.1%})" for label, row in zip(labels, policies)],
                fontsize=8.7,
            )
            sweep.invert_yaxis()
            sweep.axvline(0, color=MUTED, ls="--", lw=1)
        else:
            raw = np.array([[number(row, key) for key in ["win_rate", "low", "high"]] for row in policies])
            if raw.max() > 1:
                raw /= 100
            intervals(sweep, x, raw, BLUE)
            sweep.set_xticks(x, [label.replace(" ", "\n", 1) for label in labels], fontsize=8.7)
            sweep.axhline(0.25, color=MUTED, ls="--", lw=1)
            sweep.set_ylim(min(0.15, raw[:, 1].min() - 0.02), max(0.37, raw[:, 2].max() + 0.02))
            sweep.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    return fig


def make_games(rounds, games):
    first = games[0]
    close = min((row for row in games if row is not first), key=lambda row: number(row, "margin"))
    fig, axes = layout(
        "Two games, round by round",
        "Cumulative scores show how leads change. The player with the lowest final total wins.",
        "The first game is the first seed in the run. The close game has the smallest final winning margin among the other seeds.\n"
        "The dashed line marks 100 points. A tie for lowest at that point requires another round.",
    )
    for ax, row, description in zip(axes, [first, close], ["First game", "Close finish"]):
        winning_seat = int(row["winner"])
        sample = [r for r in rounds if r["game_id"] == row["game_id"]]
        x = np.arange(int(row["rounds"]) + 1)
        panel(ax, f"{description}  |  Game {row['game_id']}", "Cumulative points", "Completed rounds")
        for seat, color in enumerate([TEAL, BLUE, ORANGE, "#7A4E9D"]):
            scores = [number(r, "score") for r in sample if int(r["seat"]) == seat]
            ax.plot(
                x, np.r_[0, np.cumsum(scores)], color=color, marker="o", markersize=4,
                lw=2.4 if seat == winning_seat else 1.35,
                label=f"Seat {seat + 1}" + (" (won)" if seat == winning_seat else ""),
            )
        ax.axhline(100, color=MUTED, ls="--", lw=0.85, alpha=0.75)
        ax.set_xticks(x)
        ax.legend(loc="upper left", fontsize=8.4, frameon=False, ncol=2, labelcolor=MUTED)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = args.out or args.input_dir
    output.mkdir(parents=True, exist_ok=True)
    rounds, games, calls, policies = [
        read_rows(args.input_dir / f"{name}.csv") for name in ["rounds", "games", "calls", "policies"]
    ]
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10}
    )
    with PdfPages(output / "cambio-figures.pdf") as pdf:
        for name, render, inputs in [
            ("cambio-scoring", make_scores, (rounds, games)),
            ("cambio-openings", make_openings, (rounds, games)),
            ("cambio-calling", make_calls, (calls, policies, games)),
            ("cambio-gameplay", make_games, (rounds, games)),
        ]:
            fig = render(*inputs)
            fig.savefig(output / f"{name}.png", dpi=168, facecolor=fig.get_facecolor())
            pdf.savefig(fig, facecolor=fig.get_facecolor())
            plt.close(fig)


if __name__ == "__main__":
    main()
