"""Optimize a neural policy against a rotating Cambio opponent league."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from random import Random

import numpy as np

from cambio_arena import STYLES
from cambio_engine import play_game
from cambio_neural import DIMS, NeuralPlayer, TABLES, TEACHER, features, round_factory
from run_cambio_neural import write


MODELS = Path("cambio_neural_results/models.npz")
CHAMPION = Path("cambio_league_results/champion.json")
TEACHER_MODE, CLONE_MODE, GEN1_MODE = -1, 0, 1
FORMATS = ("physical", "forgetful", "perfect", "instant")
CUES = (3, 6, 8, 9, 11, 13, 16, 17, 20, 21)
ZERO = (0.,) * (len(CUES) + 1)
_LOADED = None


@dataclass(frozen=True)
class Spec:
    name: str
    modes: tuple
    anchors: tuple = (0., 0., 0.)
    deltas: tuple = (ZERO, ZERO, ZERO)


TEACHER_SPEC = Spec("teacher", (-1, -1, -1))
CLONE_SPEC = Spec("imitation", (0, 0, 0))
GEN1_SPEC = Spec("generation-1", (1, 1, 1))
WARM_STARTS = (
    CLONE_SPEC,
    GEN1_SPEC,
    Spec("clone play only", (-1, 0, -1)),
    Spec("clone call only", (-1, -1, 0)),
    Spec("gen1 play only", (-1, 1, -1)),
    Spec("clone draw and play", (0, 0, -1)),
    Spec("clone guarded", (0, 0, 0), (2.5, 2.5, 2.5)),
    Spec("gen1 guarded", (1, 1, 1), (2.5, 2.5, 2.5)),
)


def read_weights(path=MODELS):
    with np.load(path) as source:
        return tuple(tuple(source[f"{style}_{j}"] for j in range(6))
                     for style in ("imitation", "neural"))


def set_models(path):
    global _LOADED
    _LOADED = read_weights(path)


class LeaguePlayer(NeuralPlayer):
    """Reuse learned representations, with evolvable residual decision heads."""

    def __init__(self, spec, sources):
        super().__init__()
        self.spec = spec
        self.sources = sources
        residual = np.asarray(spec.deltas, dtype=np.float32)
        self.shift = residual[:, 0]
        self.deltas = np.zeros((3, DIMS[0]), dtype=np.float32)
        self.deltas[:, CUES] = residual[:, 1:]
        self.active = np.any(residual != 0, axis=1)

    def prediction(self, view, event, teacher, card=None):
        mode = self.spec.modes[event]
        if mode == TEACHER_MODE:
            return teacher
        x = features(view, event, card)
        w1, b1, w2, b2, w3, b3 = self.sources[mode]
        first = np.maximum(x @ w1 + b1, 0)
        second = np.maximum(first @ w2 + b2, 0)
        response = float(second @ w3[:, event] + b3[event])
        if self.active[event]:
            response += float(x @ self.deltas[event] + self.shift[event])
        response += self.spec.anchors[event] * (1 if teacher else -1)
        return response >= 0

    def draw(self, view):
        if view.top is None:
            return "deck"
        guided = self.spec.modes[0] == TEACHER_MODE or self.spec.anchors[0]
        teacher = guided and TEACHER.draw(view) == "discard"
        return "discard" if self.prediction(view, 0, teacher) else "deck"

    def play(self, view, card):
        if self.spec.modes[1] == TEACHER_MODE:
            return TEACHER.play(view, card)
        teacher = self.spec.anchors[1] and TEACHER.play(view, card) is not None
        return TEACHER.discard_swap(view) if self.prediction(view, 1, teacher, card) else None

    def call(self, view):
        if view.caller is not None or view.out[view.player]:
            return False
        if view.turn >= TEACHER.force_call_turn:
            return True
        guided = self.spec.modes[2] == TEACHER_MODE or self.spec.anchors[2]
        return self.prediction(view, 2, bool(guided and TEACHER.call(view)))


def load_league_policy(champion=CHAMPION, models=MODELS):
    settings = json.loads(Path(champion).read_text(encoding="utf-8"))
    return LeaguePlayer(Spec(**settings), read_weights(models))


def policy(driver):
    if isinstance(driver, str):
        return STYLES[driver]
    return LeaguePlayer(driver, _LOADED)


def play(task):
    seed, table, focal, opponents, candidate = task
    bots = [policy(driver) for driver in opponents]
    bots.insert(focal, policy(candidate))
    game = play_game(bots, seed, round_factory=round_factory(seed, TABLES[table]))
    calls = Counter(call["status"] for rnd in game["rounds"] for call in rnd["calls"]
                    if call["player"] == focal)
    return {
        "seed": seed, "table": table, "seat": focal, "win": int(game["winner"] == focal),
        "score": game["totals"][focal], "rounds": len(game["rounds"]),
        "calls": calls["success"]+calls["fail"], "failures": calls["fail"],
    }


def schedule(start, n, archive):
    rng = Random(start)
    fixtures = []
    for i in range(n):
        rivals = [
            rng.choice(("evolved", "repeat_evolved", "cautious")),
            rng.choice(("scoreboard", "clue_reader", "low_score_only", "margin_match")),
            rng.choice(archive),
        ]
        rng.shuffle(rivals)
        fixtures.append((rng.getrandbits(63), FORMATS[i % 4], (i // 4) % 4, tuple(rivals)))
    return fixtures


def mutate(parent, name, rng):
    modes = list(parent.modes)
    anchors = list(parent.anchors)
    delta = [np.array(weights, dtype=np.float32) for weights in parent.deltas]
    for head in rng.choice(3, size=rng.choice((1, 1, 2)), replace=False):
        if rng.random() < .4:
            modes[head] = int(rng.choice((-1, 0, 1)))
        if rng.random() < .7:
            anchors[head] = float(rng.choice((0., 1.25, 2.5, 5.)))
        rate = rng.choice((.35, .75, 1.4))
        delta[head] = np.clip(delta[head]*.8 + rng.normal(0., rate, len(ZERO)), -4., 4.)
    if all(mode == TEACHER_MODE for mode in modes):
        modes[int(rng.integers(3))] = CLONE_MODE
    return Spec(name, tuple(modes), tuple(anchors), tuple(tuple(map(float, w)) for w in delta))


def scores(pool, trials, fixtures):
    jobs = [(*fixture, candidate) for candidate in trials for fixture in fixtures]
    outputs = list(pool.map(play, jobs, chunksize=5))
    n = len(fixtures)
    return [outputs[i*n:(i+1)*n] for i in range(len(trials))]


def train(pool, seed, generations, train_games, playoff_games, output):
    rng = np.random.default_rng(seed)
    archive = [CLONE_SPEC, GEN1_SPEC, "red_king_pickup", "evolved"]
    elite = list(WARM_STARTS[:2])
    history, hall = [], []
    for generation in range(generations):
        candidates = list(WARM_STARTS) if generation == 0 else elite + [
            mutate(elite[int(rng.integers(len(elite)))], f"g{generation}-{i}", rng) for i in range(6)
        ]
        deals = schedule(seed + 177 + generation, train_games, archive)
        results = scores(pool, candidates + [TEACHER_SPEC], deals)
        wins = [sum(r["win"] for r in result) for result in results]
        totals = [sum(r["score"] for r in result)/train_games for result in results]
        mean = rng.random(len(candidates))
        ranking = sorted(range(len(candidates)), key=lambda i: (-wins[i], totals[i], mean[i]))
        elite = [candidates[i] for i in ranking[:2]]
        archive.append(elite[0])
        hall.append(elite[0])
        history.extend({
            "phase": "evolution", "generation": generation+1, "policy": candidate.name,
            "n": train_games, "wins": wins[i], "teacher_wins": wins[-1],
            "mean_score": totals[i], "draw_mode": candidate.modes[0],
            "play_mode": candidate.modes[1], "call_mode": candidate.modes[2],
        } for i, candidate in enumerate(candidates + [TEACHER_SPEC]))
        write(output/"training.csv", history)
        print(f"League {generation+1}: {elite[0].name} {wins[ranking[0]]}/{train_games}, teacher {wins[-1]}",
              flush=True)
    finalists = list(dict.fromkeys(elite + hall[-3:] + [CLONE_SPEC]))
    playoff = schedule(seed + 256372, playoff_games, archive)
    results = scores(pool, finalists + [TEACHER_SPEC], playoff)
    wins = [sum(r["win"] for r in result) for result in results]
    totals = [sum(r["score"] for r in result)/playoff_games for result in results]
    ranking = sorted(range(len(finalists)), key=lambda i: (-wins[i], totals[i]))
    history.extend({
        "phase": "playoff", "generation": generations, "policy": candidate.name,
        "n": playoff_games, "wins": wins[i], "teacher_wins": wins[-1],
        "mean_score": totals[i], "draw_mode": candidate.modes[0],
        "play_mode": candidate.modes[1], "call_mode": candidate.modes[2],
    } for i, candidate in enumerate(finalists + [TEACHER_SPEC]))
    write(output/"training.csv", history)
    choice = finalists[ranking[0]]
    (output/"champion.json").write_text(json.dumps(asdict(choice), indent=2)+"\n", encoding="utf-8")
    print(f"Frozen {choice.name}: {wins[ranking[0]]}/{playoff_games}, teacher {wins[-1]}", flush=True)
    return choice, archive


def run_test(pool, champion, archive, seed, n, output):
    fixtures = schedule(seed + 717144, n, archive)
    labels = ["evolved rules", "generation-1", "imitation", "league"]
    results = dict(zip(labels, scores(pool, [TEACHER_SPEC, GEN1_SPEC, CLONE_SPEC, champion], fixtures)))
    raw = [{"policy": label, **row} for label, rows in results.items() for row in rows]
    write(output/"games.csv", raw)
    summary = []
    rng = np.random.default_rng(seed)
    for condition in ("all", *FORMATS):
        indices = [i for i, f in enumerate(fixtures) if condition in ("all", f[1])]
        boot = rng.integers(0, len(indices), size=(4000, len(indices)))
        baseline = np.array([results["evolved rules"][i]["win"] for i in indices])
        generation1 = np.array([results["generation-1"][i]["win"] for i in indices])
        for label, pilot in results.items():
            rows = [pilot[i] for i in indices]
            win = np.array([row["win"] for row in rows])
            diff = win-baseline
            diff1 = win-generation1
            lo, hi = np.quantile(diff[boot].mean(axis=1), [.025, .975])
            lo1, hi1 = np.quantile(diff1[boot].mean(axis=1), [.025, .975])
            summary.append({
                "table": condition, "policy": label, "games": len(rows), "wins": win.sum(),
                "win_rate": win.mean(), "delta_vs_rules": diff.mean(), "rules_lo": lo,"rules_hi": hi,
                "delta_vs_gen1": diff1.mean(), "gen1_lo": lo1,"gen1_hi": hi1,
                "mean_score": np.mean([r["score"] for r in rows]),
                "failed_call_rate": sum(r["failures"] for r in rows)/max(1,sum(r["calls"] for r in rows)),
            })
    write(output/"summary.csv", summary)
    print("Held-out:", {row["policy"]: row["wins"] for row in summary if row["table"] == "all"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODELS)
    parser.add_argument("--output", type=Path, default=CHAMPION.parent)
    parser.add_argument("--seed", type=int, default=456191)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--train-games", type=int, default=64)
    parser.add_argument("--playoff-games", type=int, default=160)
    parser.add_argument("--holdout-games", type=int, default=480)
    args = parser.parse_args()
    sizes = (args.train_games, args.playoff_games, args.holdout_games)
    if min(args.workers, args.generations) < 1 or any(n < 4 or n % len(FORMATS) for n in sizes):
        parser.error("Use at least one generation and worker and game counts in positive blocks of four.")
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=set_models, initargs=(args.model,)) as pool:
        champion, archive = train(pool,args.seed,args.generations,args.train_games,args.playoff_games,args.output)
        run_test(pool,champion,archive,args.seed,args.holdout_games,args.output)


if __name__ == "__main__":
    main()
