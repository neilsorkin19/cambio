"""Render the expanded Cambio tournament and placement-memory sensitivity."""

import argparse
from pathlib import Path

from cambio_arena import read_records
from cambio_charts import BLUE, GRID, INK, MUTED, PAPER, TEAL, layout, panel
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np

NAMES = {
    "baseline": "Original baseline", "cautious": "Earlier cautious", "early": "Early caller",
    "evolved": "Evolved champion", "repeat_evolved": "Second evolved style",
    "calls_only": "Evolved calls only", "low_score_only": "Low score alone",
    "early_peek": "Favor early peeks", "margin_match": "Strict late matches",
    "red_king_pickup": "Take public red Kings", "scoreboard": "Adapt to the scoreboard",
    "clue_reader": "Use location clues",
}


def dot_grid(ax, keys, integer=False):
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=.75)
    ax.set_yticks(np.arange(len(keys)), [NAMES[k] for k in keys], fontsize=8)
    ax.set_ylim(len(keys)-.40,-.45)
    if not integer:
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def tournament(summary, pairs):
    mixed = sorted((r for r in summary if r["condition"] == "mixed tournament"),
                   key=lambda r: -float(r["win_rate"]))
    keys = [r["style"] for r in mixed]
    observed = {(r["style"], r["opponent"]): r for r in pairs}
    low_n = min(int(r["n"]) for r in pairs)
    high_n = max(int(r["n"]) for r in pairs)
    fig, (win, heat) = layout(
        "How twelve Cambio styles fare against each other",
        f"Balanced rotating lobbies, {int(mixed[0]['n']):,} games per style. Every seat uses the same memory rules.",
        f"Intervals are 95% game bootstrap intervals. Pair cells compare final scores and split ties, with {low_n}–{high_n} shared games per pair.\n"
        "Green means the style on the left scored lower more often than the style across the top.",
    )
    panel(win, "Full-game wins in rotating lobbies", xlabel="Share of games won")
    panel(heat, "Who scores lower head to head?")
    share = np.array([float(r["win_rate"]) for r in mixed])
    lo = np.array([float(r["lo"]) for r in mixed])
    hi = np.array([float(r["hi"]) for r in mixed])
    y = np.arange(len(keys))
    win.errorbar(share, y, xerr=np.maximum(0, [share-lo, hi-share]), color=BLUE,
                 marker="o", ls="none", lw=1.7, capsize=3)
    win.axvline(.25, color=MUTED, lw=1, ls="--")
    dot_grid(win, keys)
    win.set_yticks(y, [f"{i+1}. {NAMES[key]}" for i,key in enumerate(keys)], fontsize=8)
    scores = np.array([[float(observed[a,b]["ahead_share"]) if (a,b) in observed else np.nan
                        for b in keys] for a in keys])
    heat.imshow(scores, vmin=.3, vmax=.7, cmap="BrBG", aspect="equal")
    heat.set_xticks(y, [str(i+1) for i in y], fontsize=8)
    heat.set_yticks(y, [str(i+1) for i in y], fontsize=8)
    heat.set_xlabel("Opponent’s number in the list at left", fontsize=9, color=MUTED)
    heat.grid(False)
    for row in range(len(keys)):
        for col in range(len(keys)):
            level = scores[row, col]
            if np.isfinite(level):
                heat.text(col, row, f"{100*level:.0f}", fontsize=6.6, ha="center", va="center",
                          color="white" if abs(level-.5) > .165 else INK)
    fig.subplots_adjust(left=.17, right=.96, bottom=.22, wspace=.25)
    return fig


def generalization(summary, human, perfect):
    results = {(r["condition"], r["style"]): r for r in summary}
    keys = sorted({r["style"] for r in human},
                  key=lambda s: -float(results["strong table",s]["win_rate"]))
    n = sum(r["style"] == keys[0] for r in human)
    boot = np.random.default_rng(2122).integers(0, n, size=(2500,n))
    hs, ps, effect, bounds = [], [], [], []
    for style in keys:
        a = [r for r in human if r["style"] == style]
        b = [r for r in perfect if r["style"] == style]
        assert [r["seed"] for r in a] == [r["seed"] for r in b]
        human_win = np.asarray([int(r["win"]) for r in a])
        perfect_win = np.asarray([int(r["win"]) for r in b])
        diff = human_win - perfect_win
        hs.append(human_win.mean())
        ps.append(perfect_win.mean())
        effect.append(100*diff.mean())
        bounds.append(100*np.quantile(diff[boot].mean(axis=1), [.025,.975]))
    fig,(wins,changes) = layout(
        "Do the best strategies hold up when slots are forgotten?",
        f"{n:,} matched games per style against the earlier cautious bot and both evolved finalists.",
        "Memory changes for all four players in the replay. Right shows the win-rate change from that switch.\n"
        "Paired 95% bootstrap intervals use identical opening deals and focal seats.",
    )
    panel(wins, "Win rates against the stronger lineup", xlabel="Full-game win rate")
    panel(changes, "Effect of forgetting positions", xlabel="Change in win rate (percentage points)")
    y = np.arange(len(keys))
    wins.scatter(ps, y+.12, color=MUTED, s=32, label="Perfect placement")
    wins.scatter(hs, y-.12, color=TEAL, s=32, label="Placement can fade")
    wins.legend(loc="lower right", bbox_to_anchor=(1.01,1.11), fontsize=8,
                ncol=2, frameon=False,labelcolor=MUTED)
    low, high = np.asarray(bounds).T
    delta = np.asarray(effect)
    changes.errorbar(delta, y, xerr=np.maximum(0, [delta-low,high-delta]), color=BLUE,
                     marker="o", ls="none", lw=1.6, capsize=3)
    changes.axvline(0, color=MUTED, lw=1, ls="--")
    dot_grid(wins, keys)
    dot_grid(changes, keys, integer=True)
    fig.subplots_adjust(left=.19, right=.96, top=.71, bottom=.19, wspace=.54)
    return fig


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("directory", type=Path, nargs="?", default=Path("cambio_arena_results"))
    path = args.parse_args().directory
    summary = read_records(path/"summary.csv")
    pairs = read_records(path/"matchups.csv")
    human = read_records(path/"strong_table_games.csv")
    perfect = read_records(path/"perfect_table_games.csv")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
    with PdfPages(path/"cambio-arena-figures.pdf") as pdf:
        for title, figure in [
            ("strategy-tournament",tournament(summary,pairs)),
            ("placement-memory-test",generalization(summary,human,perfect)),
        ]:
            figure.savefig(path/(title+".png"),dpi=160,facecolor=PAPER)
            pdf.savefig(figure,facecolor=PAPER)
            plt.close(figure)


if __name__ == "__main__":
    main()
