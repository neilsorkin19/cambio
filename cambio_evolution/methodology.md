# Evolving four-player Cambio strategies

## Tournament

Every lobby uses the same rules engine with perfect recall of observed cards, zero reaction delay, equal reach time, and random resolution of simultaneous public actions. The inherited engine still grants a private cue priority when the active player already knows what will go face up. No bot sees hidden cards.

Each of seven generations has 12 genomes. A scheduled block shuffles seats and opponents and gives every genome exactly one game. Each generation plays 120 blocks, so each genome plays 120 games and the population plays 360. The four genomes with the most wins survive. Mean score breaks fitness ties. The original baseline is retained if it falls outside that group. New genomes choose each trait from two surviving parents, with a 20% chance of drawing that trait from its allowed range instead. Two entirely random genomes enter every new generation. The training total is 2,520 games.

The explored traits are the score, lead, minimum turn and unknown-card adjustment for deciding when to call, the threshold for taking a public discard, the value of own and opponent peeks, the estimated uncertainty cost of a third-or-later match, and how strongly to target the caller. Candidate policies use the same underlying decision heuristics. They play their highest estimated card when giving a punishment and only commit a grab when they remember a matching face. An intentionally false grab, timing feint, and strategy changes based on the cumulative-score threshold are outside this search.

## Held-out games

Three holdout lobbies have the original baseline in all opposing seats, the earlier cautious strategy in all opposing seats, or the next three evolved finalists in the opposing seats. Six focal choices share the same 360 seeds, opening deals, and focal seats in each table. The final generation converged around effectively the same strategy for multiple entrants. The held-out runner-up has exactly the same nine traits as the champion. Its duplicate outcome is a consistency check. The total holdout sample is 6,480 games. Intervals for changes against the baseline use a paired game-seed bootstrap.

An additional decision-swap experiment uses fresh seeds and a mixed table with a baseline bot, a cautious bot, and an evolved finalist. The experiment replaces one of the champion's decisions with the baseline version at a time. Results use 500 matched games per variant and report difference versus the full champion. Trace-based action counts are for the focal player. Fallback calls are calls at turn 60 or later. Canceled calls are excluded from the counts of calls assessed for failure.

A follow-up uses those same 500 seeds to change each of the four calling parameters separately. Treat the follow-up as a dissection of the earlier result.

## Reproduce

Run in the directory containing the engine and policy modules. Requires Python 3.10+ and NumPy.

```sh
python cambio_evolve.py --workers 2
python cambio_evolve.py --workers 2 --ablate 500
python cambio_evolve.py --workers 2 --ablate 500 --calls-only
```

Random search results describe the tested pool and policy family. A trait appearing in an elite genome can reflect its parents or interact with another trait. One-at-a-time ablations answer a narrower question by changing that trait while preserving the rest of the genome.
