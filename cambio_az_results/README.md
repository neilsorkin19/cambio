# Cambio search self-play

This experiment trains a policy and a round-value estimate from search-guided self-play. The search compares two choices at a time using sampled hidden cards. It learns when to draw the discard, keep a drawn card, or call Cambio. The existing rules choose swap slots, peeks, and card matches.

From the repository root, with Python and NumPy installed:

```powershell
python run_cambio_az.py --output work/az-20 --iterations 20 --workers 12 --champion cambio_az_results/reference_champion.json --final-games 1024
```

Each iteration saves a checkpoint, its self-play examples, and paired evaluations on physical and forgetful tables. Use the same command with `--resume` to resume after the last completed iteration. To continue an existing pilot in a new directory, use `--bootstrap path/to/pilot` with the pilot's training and evaluation settings.

The reference is the evolved rule policy. The same three opponents appear in both sides of each comparison, including the saved champion in this directory. The fixed evaluation uses 512 deals and checks search on a 48-deal subset. The final comparison uses fresh deals for checkpoints 2 and 20 and checks checkpoint 20 with only its call decision enabled.

## Results

This run continued the original two checkpoints for 18 more iterations. Across all 20 iterations it used 1,872 self-play rounds, 52,715 recorded decisions, and 419,786 simulated continuations.

| Fresh evaluation | Checkpoint 2 | Checkpoint 20 | Evolved rules |
| --- | ---: | ---: | ---: |
| Network alone, 1,024 deals | 31 | 133 | 284 |
| Network with search, 96 deals | 12 | 9 | 30 |
| Learned call decision only, 1,024 deals | — | 281 | 284 |

Network-only performance improved from 3.0% to 13.0% on fresh deals. Search did poorly on both checkpoints at eight simulations per decision. With the learned call decision as the only change, the final model was 0.3 percentage points behind the evolved rules. The paired 95% interval was −3.8 to +3.1 points.

On the fixed evaluation, the network peaked at 74 wins out of 512 at checkpoints 16 and 18, then finished at 58. The evolved rules won 130. The final one-decision checks on those deals gave 117 wins for draw source, 75 for keeping a drawn card, and 138 for calling. The call result motivated the fresh check in the table.

These results follow one training run. The model trains on scoring lowest in a round, including ties and call penalties. Evaluation measures the sole winner of a full match. Search compares two choices at each decision and approximates what other players remember.

- [Learning curve by checkpoint](learning_curve.csv)
- [Fresh evaluation by table](fresh_summary.csv)
- [Checkpoint 20](model_20.json)

## Continuation to checkpoint 100

The next run continues the same training schedule from checkpoint 20. It saves every checkpoint and evaluates every tenth one on the fixed tournament. A separate final evaluation uses a new seed and compares checkpoints 20 and 100.

```powershell
python run_cambio_az.py --output work/az-100 --bootstrap work/az-20 --iterations 100 --eval-every 10 --workers 12 --champion cambio_az_results/reference_champion.json --final-games 1024 --final-reference 20 --final-seed 19485521
```

Checkpoint 60 won 101 of 512 fixed games without search and 9 of 48 with search. The evolved rules won 130 of 512 and 12 of 48 on those draws. The [continuation curve](continuation_curve.csv) has the full checkpoint history.
