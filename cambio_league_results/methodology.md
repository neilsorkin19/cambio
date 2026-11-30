# Residual neural Cambio league

The policy starts from the two existing multilayer networks. One network was trained to imitate the evolved rules, and the other came from the first round of selection on wins. Each decision head can use either network or delegate to the evolved rules. A head that uses a network can add an adjustable offset from ten existing observation features and a variable preference for the rules’ own recommendation. The underlying neural weights stay frozen. This leaves a compact continuous search over observable adjustments and a discrete search over which model to trust.

The three heads control draw source, swap versus discard, and whether to call Cambio. The existing evolved rules still choose exact slots, use powers, and decide grabs and punishment transfers. The simulation uses the established physical, forgetful, perfect-memory, and instant table settings. All players at a table use the same memory and reaction capabilities.

The residual uses turn number, estimated lead, cumulative deficit, top discard value, drawn-card value, count of known matching own cards, estimated own score, count of own unknown cards, minimum known own card value, and cumulative own total. Each feature is drawn from the same player-specific view as the earlier models.

Five generations each match eight candidates and the rules control on 64 common seeds. The eight warm starts include both complete networks, combinations that use the rules for selected decisions, and versions that lean toward the rules when the network is near its boundary. The stronger candidates survive each generation. New candidates mutate the head source, rules preference, and observation offsets. Opponent lineups include one strong cautious or evolved rules player, another specialized rules player, and one drawn from an archive of earlier neural snapshots and fixed policies. Candidates and the rules control share seats, initial deals, and opponents.

After evolution, a 160-seed playoff selects the saved neural model. An independent 480-seed holdout compares the archived champion with the existing neural network, the imitation network, and the evolved rules. The four table types each receive 120 seeds. Paired bootstrap intervals resample whole fixtures. This measures performance in the tested opponent league. A fixed policy or neural network can remain strong even when neither is clearly best against every lineup.

## Reproduce

Run this beside the existing Cambio simulation modules and copy the earlier `cambio_neural_results/models.npz` into the expected location.

```sh
OPENBLAS_NUM_THREADS=1 python cambio_neural_league.py
```

The frozen policy can be loaded with `cambio_neural_league.load_league_policy()`.
