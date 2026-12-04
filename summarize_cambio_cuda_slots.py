"""Summarize paired GPU reaction-window results."""

import argparse
import csv
from pathlib import Path

import numpy as np


POLICIES = (
    "rules", "tight-call", "loose-call", "rush-lead", "protect-finish",
    "peek-over-face", "keep-over-peek", "pass-late-match", "grab-late-match",
    "red-early", "red-after-call", "learned-call",
)
FIELDS = (
    "win", "score", "margin", "rounds", "calls", "failed_calls",
    "reaction_windows", "reaction_grabs", "reaction_ticks", "empty_ticks",
    "late4_grabs", "late8_grabs", "opportunity",
)


def paired_win_interval(delta, rng, draws=4000):
    """Exact nonparametric paired bootstrap for {-1,0,+1} win differences."""
    n = len(delta)
    counts = np.bincount(np.asarray(delta, dtype=np.int8) + 1, minlength=3) / n
    samples = rng.multinomial(n, counts, size=draws)
    rates = (samples[:, 2] - samples[:, 0]) / n
    return [float(x) for x in np.quantile(rates, [.025, .975])]


def normal_interval(delta):
    delta = np.asarray(delta, dtype=np.float64)
    mean = float(delta.mean())
    se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
    return mean, [mean - 1.96 * se, mean + 1.96 * se]


def load(path):
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    n = 1 + max(int(row["fixture"]) for row in rows)
    slots = sorted({int(row["slots"]) for row in rows})
    data = np.zeros((len(slots), len(POLICIES), n, len(FIELDS)), dtype=np.int32)
    slot_index = {value: index for index, value in enumerate(slots)}
    policy_index = {value: index for index, value in enumerate(POLICIES)}
    filled = np.zeros((len(slots), len(POLICIES), n), dtype=np.bool_)
    for row in rows:
        si = slot_index[int(row["slots"])]
        pi = policy_index[row["policy"]]
        fixture = int(row["fixture"])
        data[si, pi, fixture] = [int(row[field]) for field in FIELDS]
        filled[si, pi, fixture] = True
    if not filled.all():
        raise ValueError("GPU CSV has missing or repeated fixtures")
    return slots, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="folder for compact summary files")
    parser.add_argument("--seed", type=int, default=892624713)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    slots, data = load(args.input)
    rng = np.random.default_rng(args.seed)
    slot_index = {value: index for index, value in enumerate(slots)}
    policy_index = {value: index for index, value in enumerate(POLICIES)}
    baseline_index = policy_index["rules"]

    summary_path = args.output / "slot_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(("slots", "policy", "games", "wins", "win_rate", "paired_win_delta_vs_rules",
                         "paired_win_ci_low", "paired_win_ci_high", "mean_score", "score_delta_vs_rules",
                         "score_ci_low", "score_ci_high", "mean_margin", "mean_rounds", "mean_calls",
                         "failed_call_rate", "grabs_per_reaction_window", "empty_slots_per_window",
                         "grabs_after_slot_four_per_game", "grabs_after_slot_eight_per_game"))
        for slots_count in slots:
            si = slot_index[slots_count]
            for policy in POLICIES:
                pi = policy_index[policy]
                row = data[si, pi]
                reference = data[si, baseline_index]
                win_delta = row[:, 0] - reference[:, 0]
                score_delta, score_ci = normal_interval(row[:, 1] - reference[:, 1])
                win_ci = paired_win_interval(win_delta, rng)
                windows = max(1, int(row[:, 6].sum()))
                writer.writerow((
                    slots_count, policy, len(row), int(row[:, 0].sum()), f"{row[:, 0].mean():.6f}",
                    f"{win_delta.mean():.6f}", f"{win_ci[0]:.6f}", f"{win_ci[1]:.6f}",
                    f"{row[:, 1].mean():.4f}", f"{score_delta:.4f}", f"{score_ci[0]:.4f}",
                    f"{score_ci[1]:.4f}", f"{row[:, 2].mean():.4f}", f"{row[:, 3].mean():.4f}",
                    f"{row[:, 4].mean():.4f}", f"{row[:, 5].sum() / max(1, row[:, 4].sum()):.6f}",
                    f"{row[:, 7].sum() / windows:.6f}", f"{row[:, 9].sum() / windows:.6f}",
                    f"{row[:, 10].sum() / len(row):.6f}", f"{row[:, 11].sum() / len(row):.6f}"))

    control_slot = slot_index.get(0)
    comparisons = []
    if control_slot is not None:
        for slots_count in slots:
            if slots_count == 0:
                continue
            si = slot_index[slots_count]
            for policy in ("rules", "learned-call"):
                pi = policy_index[policy]
                current, old = data[si, pi], data[control_slot, pi]
                win_delta = current[:, 0] - old[:, 0]
                score_delta, score_ci = normal_interval(current[:, 1] - old[:, 1])
                same = np.ones(len(current), dtype=np.bool_)
                for field in (0, 1, 2, 3, 4, 5):
                    same &= current[:, field] == old[:, field]
                comparisons.append({
                    "policy": policy, "from_slots": 0, "to_slots": slots_count,
                    "win_rate_delta": float(win_delta.mean()),
                    "win_delta_ci_95": paired_win_interval(win_delta, rng),
                    "mean_score_delta": score_delta, "score_ci_95": score_ci,
                    "same_winner_score_margin_rounds_call": float(same.mean()),
                    "same_win": float(np.mean(current[:, 0] == old[:, 0])),
                })

    saturation = []
    for low, high in ((4, 8), (8, 16)):
        if low not in slot_index or high not in slot_index:
            continue
        a, b = data[slot_index[low]], data[slot_index[high]]
        fields = ("win", "score", "margin", "rounds", "calls", "failed_calls", "reaction_grabs")
        saturation.append({
            "from_slots": low, "to_slots": high,
            "policy_fixture_pairs": int(a.shape[0] * a.shape[1]),
            "fields": {name: int(np.count_nonzero(a[:, :, i] != b[:, :, i]))
                       for name, i in zip(fields, (0, 1, 2, 3, 4, 5, 7))},
            "extra_grabs_4plus": int(b[:, :, 10].sum()),
            "extra_grabs_8plus": int(b[:, :, 11].sum()),
            "empty_slots_per_window_at_high": float(
                b[:, :, 9].sum() / max(1, b[:, :, 6].sum())),
        })

    import json
    report = {
        "fixtures_per_policy": int(data.shape[2]),
        "policies": list(POLICIES),
        "slot_counts": slots,
        "cuda_match_policy_comparisons": comparisons,
        "saturation_checks": saturation,
        "notes": [
            "Win intervals resample paired fixture differences; score intervals use paired normal standard errors.",
            "The legacy zero-slot setting runs the simulator's event-driven reaction loop.",
            "Fixed-window outcomes use learned-call weights and twelve focal tactics; non-focal seats follow the CUDA study's fixed rule lineup.",
        ],
    }
    (args.output / "slot_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"Read {data.shape[2]} paired fixtures, {len(POLICIES)} focal tactics, {len(slots)} slot settings.")
    print(f"Wrote {summary_path} and {args.output / 'slot_summary.json'}")
    for item in saturation:
        print(f"{item['from_slots']}->{item['to_slots']} slot fields that changed: {item['fields']}; "
              f"extra grabs at 4+ / 8+: {item['extra_grabs_4plus']} / {item['extra_grabs_8plus']}")


if __name__ == "__main__":
    main()
