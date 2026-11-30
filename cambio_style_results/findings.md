# Cambio strategy experiments

All four seats had perfect recall of observed cards, zero reaction delay, and equal reach time. Public ties broke at random. The engine retained the private preview head start, and the players received only their own observations and public actions. The experiments held these capabilities fixed while changing decision rules.

## What survived selection

The main evolutionary tournament ran 2,520 training games. Twelve styles competed across seven generations. The four highest-win styles survived each generation, and crossover, mutation, and new entrants populated the next one. The original baseline also remained eligible. The search varied when to call, whether to take the discard, how much to value peeks, willingness to risk a stack transfer, and pressure on a caller.

The frozen champion won 26.4% of its 1,080 held-out games across three opponent mixes, compared with 21.3% for the baseline on the same seeds. The full holdout included 6,480 games across six focal policy variants. The paired difference was +5.1 percentage points with a 95% interval of +1.9 to +8.2. The runner-up converged on exactly the same traits, so it adds no independent evidence.

| Opponents | Baseline focal win rate | Evolved focal win rate |
|---|---:|---:|
| Three baseline opponents | 23.6% | 27.5% |
| Three cautious opponents | 23.3% | 27.8% |
| Three other evolved finalists | 16.9% | 23.9% |

The main champion could call any turn. It demanded an adjusted hand estimate of at most 4 and an estimated lead of at least 4. It added three points per unknown card to its own estimate when deciding whether to call. In a separate 500-seed mixed table the full champion won 31.0%, and restoring only the original calling rule cut that to 25.2% (paired difference −5.8 percentage points, 95% interval −10.4 to −1.4). The failure rate of resolved calls rose from 17.6% to 36.5%. None of the 670 discretionary calls made by the champion had an unknown own slot. The individual changes to peeks, discard pickups, and late-match caution each had an interval spanning zero.

A second evolutionary search, started from a different seed, also chose a 4-point adjusted ceiling, three extra points per unknown slot, and an even larger required lead of 8. It placed an earlier minimum on the call than the old baseline. The value assigned to peeks differed. The second champion's fresh 300-seed tests beat the baseline in point estimates against both ordinary and cautious tables, with 95% intervals spanning zero. A one-at-a-time test on the 500 matched seeds pointed to the low score cap. Raising it from 4 to 9 reduced wins from 31.0% to 27.4%, with a paired interval of −8.0 to +0.6 percentage points. Changing the minimum turn from 1 to 6 gave 30.8%. The explicit surcharge for unknown cards did not materially change outcomes on its own. The tight cap already kept most uncertain hands from calling. The recurrence supports selective calls while leaving the best exact threshold open.

## Opening both red Kings

Both red Kings in the starter’s two opening peek slots occur in roughly one round in 1,326. The four-card set averages 12.72 before the first draw because two cards are still unknown. The experiment sampled 1,800 deals conditional on the pair, then replayed each deal under all four strategies.

| Opening decision | Opponent response | Failed immediate calls | Opener’s mean round score | Full-game win rate |
|---|---|---:|---:|---:|
| Wait | Original policy | — | 4.51 | 36.0% |
| Call immediately | Ordinary targeting | 26.8% | 11.96 | 35.9% |
| Call immediately | Infer a generally strong hand | 31.7% | 13.33 | 34.6% |
| Call immediately | Know the trigger and infer the two slots | 52.1% | 19.40 | 26.9% |

Exact inference cost 9.1 percentage points of full-game win probability versus waiting, with a paired 95% interval of −11.4 to −6.8. The ordinary-opposition immediate call was indistinguishable from waiting in full-game wins, although the waiting line built a larger first-round lead. In the 101 deals estimated at 6 or lower after the first action, calling early against ordinary opposition improved the round lead by 2.3 points on average. Full-game results in that subgroup remained uncertain.

In one replay the opener saw K♥ and K♦. They drew 3♣ and replaced a hidden 9♣, so their actual score was 4. The ordinary opponents let the opening call finish at 4. An opponent who knew the trigger discarded K♣ on their own turn, grabbed both red Kings by rank, and handed back 7♠ and A♠. The opener finished with 11 raw points against a rival’s 10 and took the +10. The waiting line scored 1 from the same deal.

## Decisions worth remembering

The tactical study started with 10,000 ordinary rounds and replayed the first eligible decision of each type from the same state. It changed one choice and used the original policy afterward.

| Decision | Paired trials | Tied for lowest or won the round | Change in final margin |
|---|---:|---:|---:|
| Use a 7–9 peek instead of swapping it for a known J, Q, or black K | 2,472 | 27.7% vs 19.4% | 1.91 points better |
| Play a known third-or-later match instead of passing | 6,630 | 10.9% vs 19.0% | 3.20 points worse |
| Take a public red King instead of drawing blind | 1,313 | 32.1% vs 28.0% | 0.43 points worse, with an interval spanning zero |

The peek comparison required an unknown own slot and excluded a known own match to the drawn rank. The round-lowest improvement was +8.3 percentage points, with a 95% interval of +6.3 to +10.3. In the first four turns alone, the peek improved the chance of scoring lowest by 8.8 percentage points (2,076 pairs). In one turn-two replay it uncovered a Queen. The player then matched their known Jack onto an opponent’s discard and later replaced the Queen with a 4. Their score was 4 versus 13 when they used the drawn 9 to swap out the Jack immediately. The late-match decline was −8.2 percentage points, with a 95% interval of −9.2 to −7.1. When the estimated transfer was less than your card's value and at least half of it, late matches still performed poorly. The subgroups with a reliably cheap gift were small.

If you shed a card worth v and receive one worth g, your score changes by g−v and the stack owner's score changes by −g. When the owner is the rival you need to beat, your relative score changes by 2g−v. For example, giving up a 9 to take a 6 lowers your own score by 3 and lowers theirs by 6. In one paired replay with that exact exchange, the taker’s score fell from 13 to 9 and their gap to the winner grew from 4 to 6.

Taking a public red King improved round-lowest frequency when the taker had a slot estimated at four points or more. The red King was later grabbed as a rank match in 15.1% of pickup replays. The evidence for improvement on score and margin was inconclusive.

## Reproduce

Run in the package directory with Python, NumPy, and Matplotlib.

```sh
python cambio_evolve.py --workers 2
python cambio_evolve.py --workers 1 --ablate 500
python cambio_evolve.py --workers 1 --ablate 500 --calls-only
python cambio_style_replicate.py
python cambio_signal.py --samples 1800 --workers 2
python cambio_tactics.py --rounds 10000 --workers 1
python cambio_style_charts.py
```

The analyses use bots that select from the tested decision families. Full-game results and conditional round replays measure different outcomes. The exact-inference opponents are a table that has learned a deterministic opening tell. They infer slots from that tell and public movements.
