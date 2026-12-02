# Training against the rules plus learned call hybrid

The frozen opponent uses the evolved rules for every decision except calling Cambio, which uses checkpoint 100. Two learner seats play against two copies of this opponent in each training round. The rollout simulations use the same opponent at the same seats.

The comparison starts both learners at checkpoint 100. The control uses plain evolved rules for the two fixed seats. Both branches get the same training deals, seat assignments, table conditions and simulation budget. Each accumulates fresh training examples from its own games.

From the repository root:

```powershell
python run_cambio_az_hybrid.py --checkpoint cambio_az_results/model_100.json --output work/az-hybrid
```

The default run trains each branch for five iterations and evaluates on fresh complete games in two lineups. One lineup uses the league champion, evolved rules and scoreboard policy. The other replaces the evolved rules opponent with the frozen hybrid. The comparison evaluates the network without search, matching the earlier network-only benchmarks.

## Results

Each branch played 960 training rounds. The hybrid branch recorded 17,289 learner decisions, and the rules branch recorded 15,167. Each decision used eight simulated continuations. The tournament used 2,048 fresh deals for each candidate in each lineup, totaling 20,480 games.

| Candidate | Standard lineup wins | Lineup with the hybrid wins |
| --- | ---: | ---: |
| Frozen hybrid | 606 | 599 |
| Evolved rules | 535 | 492 |
| Starting network | 473 | 483 |
| Network trained against rules | 554 | 518 |
| Network trained against the hybrid | 488 | 488 |

The frozen hybrid gained **3.5 percentage points** over the evolved rules in the standard lineup (paired 95% interval +1.2 to +5.8) and **5.2 points** when a hybrid was also seated as an opponent (+2.8 to +7.7).

In the standard lineup, the hybrid-trained network finished **3.2 points behind** the rules-trained network (−5.5 to −1.0). With the hybrid seated, that gap was **1.5 points** (−3.8 to +0.9). These intervals describe variation across evaluation deals for this single five-iteration training comparison.

[Paired results by table](hybrid_summary.csv)
