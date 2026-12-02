# Cambio checkpoints 20–100

The continuation ran 80 additional self-play iterations from the saved checkpoint 20. It generated 7,680 rounds, 205,701 decisions, and 1,645,608 simulated continuations. Every checkpoint was saved. The training setup stayed fixed, with evaluations every tenth iteration on the earlier deals.

## Fresh tournament

| Player | Wins | Games | Win rate |
| --- | ---: | ---: | ---: |
| Checkpoint 20, network alone | 132 | 1,024 | 12.9% |
| Checkpoint 100, network alone | 230 | 1,024 | 22.5% |
| Checkpoint 100, learned call decision only | 289 | 1,024 | 28.2% |
| Evolved rules | 266 | 1,024 | 26.0% |

The network alone gained 9.6 percentage points over checkpoint 20 (paired 95% interval +6.5 to +12.7). It was 3.5 points behind the rules. The call-only policy kept the rules for every other decision and gained 2.2 points over the rules (−1.0 to +5.5). All figures come from one training run.

With eight search simulations per decision, checkpoint 100 won 16 of 96 games and checkpoint 20 won 10. The rules alone won 21 on the same subset.

On the fixed deals, network-only wins increased from 58 at checkpoint 20 to 115 at checkpoint 100 out of 512. The rules won 130. On those same deals, checkpoint 100 won 157 games with only its call decision enabled.

- [Fresh game summary by table](fresh_summary_100.csv)
- [Learning curve](continuation_curve.csv)
- [Checkpoint 100 weights](model_100.json)
