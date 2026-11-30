# Second-generation Cambio league

The first neural net imitated the evolved rules agent, then mutated its weights for seven generations. Three follow-up projects added a residual neural league, a hidden-card sampling caller, and a caller trained on paired counterfactual rollouts. Each receives only the acting player's observable information. New challengers froze before the independent tournament.

## Rotating qualification

There were 672 qualification games. Each of the eight policies occupied all four seats in its assignments, playing 336 games in total. The tables alternated reference placement memory and triple forgetting hazard.

| Policy | Wins |
|---|---:|
| Belief-sampling caller | 29.5% |
| Residual neural | 26.8% |
| Counterfactual rollout caller | 26.5% |
| Earlier cautious | 25.6% |
| Second evolved rules style | 24.1% |
| Evolved rules control | 23.8% |
| First evolved net | 22.0% |
| Imitation net | 21.7% |

Qualification is for selection. In an independent laboratory test with a different opponent lineup, the residual neural policy won 26.5% of 480 games, against 22.5% for evolved rules and 27.7% for imitation. Those differences and the rotating result describe different opponent pools.

## Confirmation

The selected belief caller and evolved rules policy replayed 800 new initial deals in the same focal seat against the same opponents. This required 1,600 games. One setting used the reference memory dial; the other increased the placement-forgetting hazard threefold.

| Memory | Belief caller | Evolved rules | Paired win-rate difference |
|---|---:|---:|---:|
| Reference | 26.8% | 25.5% | +1.25 pp |
| Triple decay | 29.0% | 27.3% | +1.75 pp |
| Combined | 27.9% | 26.4% | +1.50 pp |

The combined paired 95% interval was −1.9 to +5.0 percentage points. The belief caller is the best new challenger in this tournament and a competitive alternative. Its measured edge over the established rules player is still uncertain.

The caller keeps the prior tactical rules and samples plausible unseen cards without replacement. It compares the caller's estimated round rank to the whole table and can adjust when cumulative totals approach the end of the game. It is an estimate using 32 samples and a hand-written allowance for later play. It does not perform an exhaustive game search.

None of these tests played against humans. They demonstrate performance against the tested simulator opponents, under a stylized timing and memory model.
