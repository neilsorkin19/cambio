# One hour optimizing for match wins

## Setup

The run started from the all-head CUDA champion (the checkpoint-85 policy) and trained on full match wins. Policy inputs included the public cumulative score before each round and the last one or three public round summaries, which record round winners and completed Cambio calls. The mixed league varied opponents and seating. Periodic checks showed the RTX 3070 Laptop GPU at 100% utilization during self-play.

The main run used four search continuations per decision, 192 self-play matches per epoch, and 1,536 paired deals per arena lineup per epoch. A one-hour wall-clock limit completed 49 epochs.

## Results

| Measure | Result |
| --- | ---: |
| Self-play matches | 9,408 |
| Recorded decisions | 292,230 |
| Paired arena deals across both lineups | 150,528 |
| Invalid games | 0 |
| Promoted checkpoints | 0 |
| Final champion | Original checkpoint 85 |

The challenger did not become stronger on average. Across the 49 epoch candidates, its mean win difference was **−0.96 percentage points** on the champion-only table and **−0.99 points** on the mixed league. The incumbent stayed protected by the promotion gate.

The best point estimate in the training arenas was epoch 44 (+0.72 points versus the champion table and +1.76 on the mixed league). On a fresh holdout of 12,288 paired deals per lineup, that checkpoint lost **1.20 points** to the champion (95% interval −1.83 to −0.58) and **0.70 points** to the mixed league (−1.43 to +0.03). Its apparent training-arena improvement did not hold up.

## Search-budget control

I first ran ten epochs with two continuations per decision. In this search, the first two visits always test each action once, so the visit-based policy target is exactly 50/50 for every decision. The control lost by **15.3 points** on the champion table and **18.3 points** on the mixed league, with no promotions. The runner now rejects budgets below three searches to prevent that non-learning setting.

## Takeaway

This hour did not produce a god-tier player or a stronger champion. Four-search match-win self-play stayed close to baseline but averaged about one point worse, and the strongest-looking candidate lost its independent test. The next useful change is to improve the training targets or search depth before spending another long run; simply accumulating more epochs with this setup is not supported by these results.

## Reproducibility

Main run settings: seed 94,365,131; match objective; four searches; 192 self-play matches and 1,536 paired deals per lineup per epoch; expanded league; three fit passes; learning rate 0.001; six recent replay epochs. Training data, checkpoints, and native binaries remain in the local run folder. The repository contains the manifest, per-epoch arena CSVs, epoch summary, and independent holdout.

Run command:

```powershell
.\.venv\Scripts\python.exe -u run_cambio_cuda_selfplay.py --output outputs\cuda-match-win-hour-sims4 --bootstrap cambio_az_results\cuda_selfplay_champion.json --bootstrap-heads all --expanded-league --objective match --epochs 100 --time-limit-seconds 3600 --games 192 --arena-games 1536 --simulations 4 --gpu-batch 64 --fit-passes 3 --seed 94365131
```

See [per-epoch arena data](cuda_match_win_hour/epoch_summary.csv), [full manifest](cuda_match_win_hour/manifest.json), [independent holdout games](cuda_match_win_hour/holdout_epoch_0044.csv), and [two-search control](cuda_match_win_hour/two_search_control/manifest.json).

