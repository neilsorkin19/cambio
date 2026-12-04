"""Train a Cambio policy/value agent with native CUDA self-play and PyTorch CUDA."""

import argparse
import csv
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import zlib

import numpy as np

from cambio_az_network import HEADS, INPUTS as LEGACY_INPUTS, PolicyValue as LegacyPolicyValue

WEIGHTS = ("w1", "b1", "w2", "b2", "wp", "bp", "wv", "bv")
ALL_HEADS = (1 << len(HEADS)) - 1
INPUTS = 64
CALL_ONLY = 1 << HEADS.index("call")
WIDTH = INPUTS + 3
FIXTURE_BLOCK = 1 << 20
ROOT = Path(__file__).resolve().parent
BINARY = "cambio_cuda_selfplay.exe" if os.name == "nt" else "cambio_cuda_selfplay"
LINEUPS = ("champion table", "mixed league")
CONFIG_KEYS = ("seed", "games", "arena_games", "simulations", "arena_simulations", "horizon",
               "fit_passes", "learning_rate", "replay_epochs", "replay_samples", "train_heads",
               "league_tolerance", "bootstrap_crc", "bootstrap_heads", "expanded_league", "objective")


class PolicyValue:
    """CUDA checkpoints add sixteen public history inputs to the original network."""

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") == "cambio-policy-value-v1":
            model = LegacyPolicyValue.load(path)
            model.w1 = np.pad(model.w1, ((0, INPUTS - LEGACY_INPUTS), (0, 0)))
            return cls.from_weights({name: getattr(model, name) for name in WEIGHTS})
        if (payload.get("format") != "cambio-cuda-policy-value-v2" or payload.get("inputs") != INPUTS
                or tuple(payload.get("heads", ())) != HEADS):
            raise ValueError(f"Unsupported CUDA checkpoint: {path}")
        return cls.from_weights(payload["weights"])

    @classmethod
    def from_weights(cls, weights):
        model = cls()
        legacy = LegacyPolicyValue()
        for name in WEIGHTS:
            shape = (INPUTS, 32) if name == "w1" else getattr(legacy, name).shape
            values = np.asarray(weights[name], dtype=np.float32)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid CUDA checkpoint weights for {name}")
            setattr(model, name, values)
        return model

    def save(self, path):
        if not self.w1[LEGACY_INPUTS:].any():
            legacy = LegacyPolicyValue()
            for name in WEIGHTS:
                setattr(legacy, name, self.w1[:LEGACY_INPUTS] if name == "w1" else getattr(self, name))
            legacy.save(path)
            return
        payload = {"format": "cambio-cuda-policy-value-v2", "inputs": INPUTS, "heads": list(HEADS),
                   "weights": {name: getattr(self, name).tolist() for name in WEIGHTS}}
        Path(path).write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def save_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def save_weights(path, entries):
    with path.open("wb") as out:
        out.write(struct.pack("<4i", *(mask for _, mask in entries)))
        for network, _ in entries:
            for name in WEIGHTS:
                values = getattr(network, name)
                if name == "w1" and values.shape[0] == LEGACY_INPUTS:
                    values = np.pad(values, ((0, INPUTS - LEGACY_INPUTS), (0, 0)))
                out.write(np.asarray(values, dtype="<f4").tobytes())


def fit(network, replay, samples, learning_rate, passes, seed, device):
    import torch
    from torch.nn import functional as fn

    rng = np.random.default_rng(seed)
    snapshots = []
    remaining = samples
    for i, path in enumerate(replay):
        with np.load(path, allow_pickle=False) as saved:
            rows = saved["examples"]
        if rows.shape[1] == LEGACY_INPUTS + 3:
            features = np.pad(rows[:, :LEGACY_INPUTS], ((0, 0), (0, INPUTS - LEGACY_INPUTS)))
            rows = np.concatenate((features, rows[:, LEGACY_INPUTS:]), axis=1)
        # Give recent and old epochs similar weight, with spare budget carried forward.
        take = min(len(rows), remaining // (len(replay) - i))
        if take < len(rows):
            rows = rows[rng.choice(len(rows), take, replace=False)]
        snapshots.append(rows)
        remaining -= take
    rows = torch.as_tensor(np.concatenate(snapshots), device=device)
    x = rows[:, :INPUTS]
    heads = rows[:, INPUTS].long().unsqueeze(1)
    targets = rows[:, INPUTS + 1:]
    params = [torch.nn.Parameter(torch.tensor(getattr(network, name), device=device))
              for name in WEIGHTS]
    w1, b1, w2, b2, wp, bp, wv, bv = params

    def evaluate(ids):
        hidden = torch.relu(torch.relu(x[ids] @ w1 + b1) @ w2 + b2)
        logits = (hidden @ wp + bp).gather(1, heads[ids]).squeeze(1)
        value = (hidden @ wv + bv).squeeze(1)
        policy_loss = fn.binary_cross_entropy_with_logits(logits, targets[ids, 0])
        value_loss = fn.binary_cross_entropy_with_logits(value, targets[ids, 1])
        return policy_loss, value_loss

    optimizer = torch.optim.AdamW(params, lr=learning_rate, fused=True)
    generator = torch.Generator(device=device).manual_seed(seed)
    for _ in range(passes):
        order = torch.randperm(len(x), device=device, generator=generator)
        for ids in order.split(1024):
            optimizer.zero_grad(set_to_none=True)
            policy_loss, value_loss = evaluate(ids)
            (policy_loss + value_loss).backward()
            optimizer.step()
    with torch.no_grad():
        loss_ids = torch.arange(min(8192, len(x)), device=device)
        losses = [float(v) for v in evaluate(loss_ids)]
        for name, param in zip(WEIGHTS, params):
            setattr(network, name, param.detach().cpu().numpy())
    return dict(samples=len(x), policy_loss=losses[0], value_loss=losses[1])


def summarize(path, games):
    wins = np.loadtxt(path, dtype=np.int32, delimiter=",", skiprows=1, ndmin=2)
    if wins.shape != (len(LINEUPS) * games, 4) or not np.isin(wins[:, 2:], [0, 1]).all():
        raise RuntimeError("CUDA arena returned incomplete results")
    results = {}
    for lineup, name in enumerate(LINEUPS):
        fixtures = wins[wins[:, 0] == lineup]
        if not np.array_equal(fixtures[:, 1], np.arange(games)):
            raise RuntimeError(f"Missing or repeated fixtures for {name}")
        challenger, champion = fixtures[:, 2:].T
        delta = challenger - champion
        mean = float(delta.mean())
        stderr = float(delta.std(ddof=1) / np.sqrt(len(delta)))
        results[name] = {
            "games_per_agent": len(delta),
            "challenger_wins": int(challenger.sum()), "champion_wins": int(champion.sum()),
            "difference": mean, "lower_95_one_sided": mean - 1.645 * stderr,
        }
    return results


def write_curve(output, history):
    fields = ("epoch", "promoted", "train_games", "decisions", "train_seconds", "fit_seconds",
              "arena_seconds", "lineup", "games_per_agent", "challenger_wins", "champion_wins",
              "difference", "lower_95_one_sided")
    pending = output / "learning_curve.tmp"
    with pending.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for epoch in history:
            common = {key: value for key, value in epoch.items() if key in fields}
            for lineup, stats in epoch["arena"].items():
                writer.writerow(dict(common, lineup=lineup, **stats))
    pending.replace(output / "learning_curve.csv")


def fixtures(seed, epoch, stream, lane_stride=FIXTURE_BLOCK):
    lane, block = divmod(epoch, 1024)
    return (seed + (block * 4 + stream) * FIXTURE_BLOCK + lane * lane_stride) & 0xffffffff


def fixture_progress(history, skip):
    previous = 0
    reserved = set()
    for row in history:
        current = row.get("fixture_epoch", row["epoch"])
        reserved.update(n % 1024 for n in range(previous + 1, current))
        previous = current
    reserved.update(n % 1024 for n in range(previous + 1, previous + skip + 1))
    return previous + skip, reserved


def native(args, mode, games, seed, simulations, weights, output):
    start = perf_counter()
    objective_arg = ["match"] if getattr(args, "objective", "round") == "match" else []
    subprocess.run(
        [str(args.executable.resolve()), mode, str(games), str(seed), str(simulations),
         str(args.horizon), str(weights), str(output), str(args.gpu_batch), *objective_arg],
        check=True,
    )
    return round(perf_counter() - start, 3)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--executable", type=Path, default=ROOT / BINARY)
    parser.add_argument("--bootstrap", type=Path, default=ROOT / "cambio_az_results/model_100.json")
    parser.add_argument("--bootstrap-heads", choices=("all", "call"), default="call",
                        help="Action heads used by the starting checkpoint.")
    parser.add_argument("--expanded-league", action="store_true",
                        help="Train against more styles and check promotions against the starting checkpoint.")
    parser.add_argument("--objective", choices=("match", "round"), default="match",
                        help="Train on full-match wins, or reproduce the older round-lowest objective.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--time-limit-seconds", type=float, default=None,
                        help="Stop after the current epoch once this many seconds have elapsed.")
    parser.add_argument("--skip-fixture-epochs", type=int, default=0,
                        help="Skip reserved seed blocks, for example after a separate evaluation.")
    parser.add_argument("--games", type=int, default=4080, help="Self-play matches per epoch.")
    parser.add_argument("--arena-games", type=int, default=8184, help="Paired deals per lineup per epoch.")
    parser.add_argument("--simulations", type=int, default=12, help="Root continuations per decision.")
    parser.add_argument("--arena-simulations", type=int, default=0,
                        help="Play both arena agents with this search budget, or 0 for direct play.")
    parser.add_argument("--horizon", type=int, default=10,
                        help="Continuation turns before learned value with the round objective.")
    parser.add_argument("--fit-passes", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--replay-epochs", type=int, default=6)
    parser.add_argument("--replay-samples", type=int, default=262144)
    parser.add_argument("--train-heads", choices=("all", "call"), default="all",
                        help="Enable all learned actions, or keep the hybrid's rule-based card decisions.")
    parser.add_argument("--league-tolerance", type=float, default=.01,
                        help="Allowed loss in measured win rate in the mixed league.")
    parser.add_argument("--gpu-batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=72465131)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not (args.epochs >= 1 and 0 <= args.seed <= 0xffffffff):
        parser.error("Use a positive epoch count and a 32-bit unsigned seed")
    if (not 0 <= args.skip_fixture_epochs < 1024 or
            args.time_limit_seconds is not None and not 0 < args.time_limit_seconds < float("inf")):
        parser.error("Use a fixture skip from 0 to 1,023 and a positive finite time limit")
    if any(g % 24 or not 24 <= g <= FIXTURE_BLOCK for g in (args.games, args.arena_games)):
        parser.error("Both game counts must be positive multiples of 24, at most 1,048,576")
    # The first two visits deliberately try both actions once; a budget of two
    # therefore gives every training decision the same 50/50 policy target.
    if (args.simulations < 3 or args.arena_simulations < 0 or args.arena_simulations == 1
            or not 1 <= args.horizon <= 400 or not 32 <= args.gpu_batch <= 4096):
        parser.error("Use >=3 search simulations (or 0 in arena), horizon 1–400, batch 32–4,096")
    if not (args.fit_passes >= 1 and args.replay_samples >= args.replay_epochs >= 1
            and 0 < args.learning_rate <= 1 and 0 <= args.league_tolerance <= 1):
        parser.error("Check fit passes, learning rate, replay window, and league tolerance")
    if not args.executable.is_file():
        parser.error(f"Build the native CUDA runner first: {args.executable}")
    args.bootstrap_crc = zlib.crc32(args.bootstrap.read_bytes())
    return args


def main():
    args = parse_args()
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA-enabled PyTorch build and NVIDIA GPU are required.")
    device = torch.device("cuda:0")
    print(f"Using {torch.cuda.get_device_name(device)} with PyTorch CUDA {torch.version.cuda} "
          f"| Objective: {args.objective}", flush=True)
    output = args.output.resolve()
    config = {name: getattr(args, name) for name in CONFIG_KEYS}
    bootstrap = (PolicyValue.load(args.bootstrap), ALL_HEADS if args.bootstrap_heads == "all" else CALL_ONLY)
    checkpoint_zero = "model_0000.json"
    if args.resume:
        state = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        state["config"].setdefault("bootstrap_heads", "call")
        state["config"].setdefault("expanded_league", False)
        state["config"].setdefault("objective", "round")
        if state["config"] != config or args.epochs < len(state["epochs"]):
            raise SystemExit("Resume requires the original training settings and a target at least as large.")
    else:
        output.mkdir(parents=True, exist_ok=False)
        bootstrap[0].save(output / checkpoint_zero)
        state = {"config": config, "champion": checkpoint_zero, "archive": checkpoint_zero, "epochs": []}
        save_json(output / "manifest.json", state)
    write_curve(output, state["epochs"])
    mask = ALL_HEADS if args.train_heads == "all" else CALL_ONLY
    fixture_epoch, reserved = fixture_progress(state["epochs"], args.skip_fixture_epochs)
    lane_stride = 1 << (max(args.games, args.arena_games) - 1).bit_length()
    if args.expanded_league:
        lane_stride *= 2
    fixture_limit = 1024 * (FIXTURE_BLOCK // lane_stride)
    if len(reserved) == 1024 or fixture_epoch + args.epochs - len(state["epochs"]) >= fixture_limit:
        raise SystemExit("The requested epochs exceed the available nonoverlapping fixture seeds.")
    begun = perf_counter()

    def entry(name):
        return bootstrap if name == checkpoint_zero else (PolicyValue.load(output / name), mask)

    for epoch in range(len(state["epochs"]) + 1, args.epochs + 1):
        if args.time_limit_seconds is not None and perf_counter() - begun >= args.time_limit_seconds:
            print(f"Reached the time limit after epoch {epoch - 1}.", flush=True)
            break
        fixture_epoch += 1
        while fixture_epoch % 1024 in reserved:
            fixture_epoch += 1
        if fixture_epoch >= fixture_limit:
            raise SystemExit("Ran out of nonoverlapping fixture seeds.")
        print(f"Epoch {epoch}/{args.epochs} | self-play with {state['champion']}", flush=True)
        champion = entry(state["champion"])
        archive = entry(state["archive"])
        latest = state["epochs"][-1]["checkpoint"] if state["epochs"] else checkpoint_zero
        start_from_champion = args.expanded_league or args.objective == "match"
        candidate = PolicyValue.load(output / (state["champion"] if start_from_champion else latest))
        checkpoint = f"model_{epoch:04}.json"
        replay_name = f"selfplay_{epoch:04}.npz"
        arena_name = f"arena_{epoch:04}.csv"
        anchor_name = f"anchor_{epoch:04}.csv"
        anchor = None
        suffix = "-league" if args.expanded_league else ""
        with TemporaryDirectory(prefix=f".epoch-{epoch}-", dir=output) as temporary:
            temp = Path(temporary)
            weights = temp / "weights.bin"
            save_weights(weights, [bootstrap, champion, (candidate, mask), archive])
            train_time = native(args, "train" + suffix, args.games, fixtures(args.seed, fixture_epoch, 0, lane_stride),
                                args.simulations, weights, temp / "examples.bin")
            raw = np.fromfile(temp / "examples.bin", dtype="<f4")
            examples = raw.reshape(-1, WIDTH)
            if (not len(examples) or not np.isfinite(examples).all()
                    or not np.isin(examples[:, INPUTS], range(len(HEADS))).all()
                    or ((examples[:, -2:] < 0) | (examples[:, -2:] > 1)).any()):
                raise RuntimeError("CUDA self-play did not produce valid search examples")
            if args.objective == "match" and not np.isin(examples[:, -1], (0., 1.)).all():
                raise RuntimeError("Full-match training requires binary match outcomes")
            decisions = len(examples)
            np.savez_compressed(temp / replay_name, examples=examples)
            del raw, examples
            first = max(0, epoch - args.replay_epochs)
            replay = [output / row["replay"] for row in state["epochs"][first:]]
            replay.append(temp / replay_name)
            started = perf_counter()
            training = fit(candidate, replay, args.replay_samples, args.learning_rate, args.fit_passes,
                           fixtures(args.seed, fixture_epoch, 3, lane_stride), device)
            fit_time = round(perf_counter() - started, 3)
            candidate.save(temp / checkpoint)
            save_weights(weights, [bootstrap, champion, (candidate, mask), archive])
            seed = fixtures(args.seed, fixture_epoch, 1, lane_stride)
            arena_time = native(args, "arena" + suffix, args.arena_games, seed, args.arena_simulations,
                                weights, temp / arena_name)
            arena = summarize(temp / arena_name, args.arena_games)
            promote = (arena[LINEUPS[0]]["lower_95_one_sided"] > 0
                       and arena[LINEUPS[1]]["difference"] >= -args.league_tolerance)
            if promote and args.expanded_league:
                save_weights(weights, [bootstrap, bootstrap, (candidate, mask), archive])
                arena_time += native(args, "arena-league", args.arena_games,
                                     (seed + lane_stride // 2) & 0xffffffff,
                                     args.arena_simulations, weights, temp / anchor_name)
                anchor = summarize(temp / anchor_name, args.arena_games)
                promote = (anchor[LINEUPS[1]]["difference"] >= 0 and
                           min(stats["lower_95_one_sided"] for stats in anchor.values())
                           >= -args.league_tolerance)
                (temp / anchor_name).replace(output / anchor_name)
            for name in (checkpoint, replay_name, arena_name):
                (temp / name).replace(output / name)
        if promote:
            state["archive"], state["champion"] = state["champion"], checkpoint
        state["epochs"].append({
            "epoch": epoch, "fixture_epoch": fixture_epoch, "checkpoint": checkpoint,
            "replay": replay_name, "arena_file": arena_name,
            "promoted": promote, "train_games": args.games, "decisions": decisions,
            "train_seconds": train_time, "fit_seconds": fit_time, "arena_seconds": arena_time,
            "training": training, "arena": arena,
            "anchor_arena": anchor,
        })
        save_json(output / "manifest.json", state)
        write_curve(output, state["epochs"])
        changes = ", ".join(f"{name}: {stats['difference']:+.2%}" for name, stats in arena.items())
        print(f"  {changes} | champion {state['champion']} | "
              f"{train_time:.1f}s self-play, {fit_time:.1f}s fit, {arena_time:.1f}s arena", flush=True)


if __name__ == "__main__":
    main()
