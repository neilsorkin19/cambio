# Training against the rules plus learned call hybrid

The frozen opponent uses the evolved rules for every decision except calling Cambio, which uses checkpoint 100. Two learner seats play against two copies of this opponent in each training round. The rollout simulations use the same opponent at the same seats.

The comparison starts both learners at checkpoint 100. The control uses plain evolved rules for the two fixed seats. Both branches get the same training deals, seat assignments, table conditions and simulation budget. Each accumulates fresh training examples from its own games.

From the repository root:

```powershell
python run_cambio_az_hybrid.py --checkpoint cambio_az_results/model_100.json --output work/az-hybrid
```

The default run trains each branch for five iterations and evaluates on fresh complete games in two lineups. One lineup uses the league champion, evolved rules and scoreboard policy. The other replaces the evolved rules opponent with the frozen hybrid. The comparison evaluates the network without search, matching the earlier network-only benchmarks.
