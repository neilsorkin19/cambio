# Expanded Cambio strategy tournament

## Memory

A memory step is one table draw. The requested probabilities apply over four draws, one trip around the table. The simulator takes the fourth root of those probabilities to apply a small independent chance of forgetting at each step. On the first draw of a round, the opening peeks are fresh. A new deal resets knowledge.

| Set being tracked | Retention over four draws |
|---|---:|
| Your own set, any size | 99% |
| Opponent with one card | 96% |
| Opponent with two cards | 95% |
| Opponent with four cards | 93% |
| Opponent with six cards | 91% |
| Opponent with eight or more cards | 89% |

Opponent retention is 97% minus one percentage point per occupied card, capped at eight. Punishment cards count when occupied. After forgetting a slot, the card's identity remains a clue tied to the possible slots. Public movement updates the candidate slots. A peek or public reveal restores exact knowledge for the people who saw it. The engine records placement loss for face-down cards. Public discard visibility and tracking remain the same as in the prior engine.

Each bot receives the same kind of view. Most of the strategies act on exact placements they remember. The location-clue strategy additionally deduces a placement when only one slot remains possible and uses unresolved cards in its call estimate. The engine does not feed true hidden slots back into choices. A stress audit with much higher forgetting checked more than 100,000 clue observations and found that the memorized card's actual slot remained in the public-information candidate set. The engine also checks card conservation after each round.

## Strategies

| Policy | Main distinction |
|---|---|
| Original baseline | Estimated 9 or less, lead at least 2, turn 6 onward |
| Earlier cautious | Estimated 6 or less, lead at least 4, turn 9 onward |
| Early caller | Estimated 15 or less, no estimated deficit, turn 3 onward |
| Evolved champion | Estimated 4 or less with an uncertainty surcharge, selective discard pickups and high value for peeks |
| Second evolved style | Similar cap, bigger estimated lead, different peek and swap priorities |
| Evolved calls only | Original play with the evolved champion's calling rule |
| Low score alone | Estimated 4 or less, no deficit required, no uncertainty surcharge |
| Favor early peeks | Evolved calling, with more 7–9 peeks in the first eight turns when a high own card is known |
| Strict late matches | Evolved calling, with own third-or-later grabs only if the discarded card exceeds twice the estimated gift |
| Take public red Kings | Evolved calling and looser red-King pickup when replacing an estimated 4 or higher |
| Adapt to the scoreboard | Evolved calling, but adjusts if a rival is projected to put the game over 100 |
| Use location clues | Evolved calling, with location deductions and estimates from remembered identities |

Reaction and reach timing are the same for all policies. The existing private head start and random tie rules apply. All variants use the shared turn-60 call fallback when no call is active. This is a strategy convention, separate from the house rules.

## Evaluation

The rotating tournament uses 600 independently shuffled blocks. Each block seats every style once across three four-player tables, so there are 1,800 full games. Ranking uses full-game wins, and pair cells count how often a style finishes ahead of a specific rival in their shared games. Exact ties count as half in pair cells.

All twelve styles then play 500 matched seeds against three original bots. The five rotating leaders plus the earlier controls are tested on fresh fixtures against a table with the original evolved champion, the second evolved style, and the earlier cautious bot. Both challenge tables use the same fixtures. The stronger table then replays those fixtures with perfect placement for all four seats. Common seeds match the first deal and focal seat. Future trajectories can diverge as different strategies alter turn choices, stack races and reshuffles. Paired intervals bootstrap the whole game seed.

## Reproduce

Run these commands from the package directory with Python, NumPy and Matplotlib.

```sh
python cambio_arena.py
python cambio_arena_charts.py
```
