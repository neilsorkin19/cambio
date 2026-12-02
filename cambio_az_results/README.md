# Cambio search self-play

This experiment trains a policy and a round-value estimate from search-guided self-play. The search compares two choices at a time using sampled hidden cards. It learns when to draw the discard, keep a drawn card, or call Cambio. The existing rules choose swap slots, peeks, and card matches.

From the repository root, with Python and NumPy installed:

```powershell
python run_cambio_az.py --output work/az-20 --iterations 20 --workers 12 --champion cambio_az_results/reference_champion.json --final-games 1024
```

Each iteration saves a checkpoint, its self-play examples, and paired evaluations on physical and forgetful tables. Use the same command with `--resume` to resume after the last completed iteration. To continue an existing pilot in a new directory, use `--bootstrap path/to/pilot` with the pilot's training and evaluation settings.

The reference is the evolved rule policy. The same three opponents appear in both sides of each comparison, including the saved champion in this directory. The fixed evaluation uses 512 deals and checks search on a 48-deal subset. The final comparison uses fresh deals for checkpoints 2 and 20.

## First eight checkpoints

The first eight checkpoints include the two saved pilot iterations. On the same 512 deals, the policy went from 18 wins at checkpoint 2 to 45 at checkpoint 8. The rules won 130. With search, checkpoint 8 won 4 of 48 games against 12 for the plain rules. The [learning curve](learning_curve.csv) records results by table and checkpoint.
