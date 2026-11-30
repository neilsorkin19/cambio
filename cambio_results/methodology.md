# Cambio simulation methodology

## Design

The primary sample consists of 1,000 complete four-player games with the same baseline policy in all four seats. The first starter is random and rotates clockwise each round. Each game uses a single standard deck per round, a cumulative target of 100, and additional rounds to break ties for the lowest cumulative score. The engine checks that all 52 cards are accounted for after each round.

Each game seed is replayed three more times to compare calling strategies. The same seat, selected randomly per game, uses an alternate call policy while the other three remain at baseline. The first deal and starter are matched within each set of runs. Subsequent game states can diverge, including shuffle sequences after any new reshuffle. The figure's win-rate differences use a paired 95% bootstrap interval over game seeds.

## What the players know

Players perfectly remember the identities and positions of all cards they have observed and track publicly observable moves, including the position of a card put into a set from the discard pile. The engine passes each player their own view, with unknown faces hidden. A blind swap carries existing knowledge of the moved cards to their new positions. A card drawn face down is visible only to the drawer.

Reactions are instantaneous after a player receives a cue. Private previews of an outgoing card give the active player first access to a prepared match. When several public grabs or a power are ready together, the engine chooses uniformly among those ready actions and evaluates the new state. A Queen peek can be followed immediately by a matching grab. In the final matching window, the automated equivalent of unanimous assent is that no player proposes a further action.

## How the players choose

The bots estimate unknown slots from the mean of the card values they have yet to locate. They prefer to replace expensive cards, use beneficial powers, and make known matches with a positive estimated payoff. They take public discards only when the estimated improvement is large. The stack owner generally gives away their highest estimated card. These heuristics use no hidden card faces. They do not model feints or intentional wrong grabs. A bot also leaves grabs from another player's set on a third party's stack to the stack owner.

The following are estimated point totals and leads, not the actual hidden scores. A lead equals the lowest opponent estimate minus the player's own estimate. Turn numbers count individual draws from the start of the round across all four seats.

| Calling policy | Own estimate at most | Estimated lead at least | First eligible turn |
|---|---:|---:|---:|
| Baseline | 9 | 2 | 6 |
| Early | 15 | 0 | 3 |
| Cautious | 6 | 4 | 9 |
| Score-only | 9 | Any | 6 |

A shared fallback calls at turn 60 if no call is active. The fallback is a strategy convention that prevents the bots from waiting indefinitely. Results describe these policies in this matchup. The best possible strategy under the rules is an open question.

## Reproduce

Run these commands from the code directory with Python, NumPy, and Matplotlib installed.

```sh
python cambio_experiment.py --games 1000 --seed 20261129 --output cambio_results
python cambio_charts.py cambio_results
```

The output includes game totals, one row per player per round, call outcomes, paired policy results, a machine-readable summary, and event-level traces for two full games. In the traces, players and slots are zero-indexed. Card IDs 0–51 are grouped by rank from ace to king, with suit order hearts, diamonds, clubs, spades.
