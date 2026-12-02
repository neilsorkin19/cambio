# Cambio field guide from 25.2 million CUDA games

## Rules to try at the table

| Situation | What to do | Change in match wins on relevant deals |
| --- | --- | ---: |
| You draw a 7, 8, or 9. You have an unknown own card, no known match to the drawn rank, and would replace a known Jack, Queen, or black King. | Use the peek. | **+2.26 points** (95% interval +2.16 to +2.36) |
| You can make the third or later match on someone else's discard stack. You would receive a card from the stack owner. | Usually pass. In particular, avoid automatically matching every positive card. | Passing when the baseline would match gained **+1.50 points**. Automatically matching cost **−7.31 points** on the deals where that policy differed. |
| A public red King appears and your replacement slot is worth an estimated 4 points or more. | Be selective early. After a Cambio call, give the pickup more weight. | Extra pickups in turns 1–12 before a call cost **−0.98 points**. Extra pickups after a call gained **+3.18 points**. |
| You have a cumulative lead of at least 12 points. | Keep judging your current hand and the risk of a failed call. | Calling on the lead alone cost **−13.19 points** (60.53% to 47.34%). |

The match figures above count games where the policy would change at least one decision on the reference trajectory. Each alternative uses its rule throughout the game. Across *all* deals, the changes were +0.71 points for extra peeks, +0.19 for passing late matches, −7.16 for automatic late matches, −0.16 for extra early red Kings, +0.25 for extra post-call red Kings, and −2.96 for calling on a lead alone.

The learned-call hybrid remained strongest, at 27.30% versus 24.87% for the reference. Moving the simple call threshold from 4 to 0 or from 4 to 7 (and reducing the required hand lead from 4 to 3) both hurt. The tighter rule had fewer penalties and still won fewer matches. Calling near the finish whenever a tested lead and projected score cushion aligned also hurt. These findings apply to the tested triggers and leave room for other calls that make sense in a given match.

## Opening hand chart

Add the values of the two cards you are allowed to look at when the match starts. This table describes full-match win rates, averaged over the two lineups and both memory settings. Lower opening totals are better, but even a high pair leaves a meaningful chance over a full game.

| Total of the two visible cards | Matched deals | Reference win rate | Learned-call win rate |
| --- | ---: | ---: | ---: |
| 3 or less | 87,116 | 27.67% | 30.64% |
| 4–6 | 183,630 | 26.10% | 28.80% |
| 7–10 | 411,440 | 25.33% | 27.82% |
| 11–15 | 600,135 | 24.63% | 27.03% |
| 16 or more | 814,831 | 24.25% | 26.54% |

## Cross-check with the original simulator

The independent Python check used 2,048 fresh matched deals per policy and the original physical and forgetful tables. Calling on a 12-point lead alone lost 4.2 points versus the rules (95% interval −5.6 to −2.8). Automatically grabbing late matches lost 7.5 points (−9.7 to −5.3). The peek policy won 582 games and the keep policy won 552. The paired interval for that 1.5-point advantage spanned zero (−0.1 to +3.1). The red King comparisons come from the CUDA model.

## How the study ran

- Twelve focal policies played 1,048,576 common deals in each of two four-player lineups, for 25,165,824 complete matches to 100. Seats rotate and half the deals use more memory loss. The two lineups have independent seeds and the second includes a learned-call opponent.
- The CUDA engine includes powers, public and private knowledge, reactions, rank matches, gift transfers, and call penalties. It approximates reaction and reach timing, reuses vacant slots for transfers, and discards forgotten identities when their location is lost. The Python engine keeps those identities as clues. The learned policy receives the original feature layout with the unavailable clue count set to zero.
- The RTX 3070 batches took about 54 and 74 seconds, including result copies, aggregation, and CPU parity checks. We checked card conservation after every round and compared all recorded result fields to the native CPU implementation on the first 384 fixtures per policy per lineup. This tests the CUDA port against its host implementation. The independent Python check above provides a separate check on three tactics under the original engine.

From the repository root and a Visual Studio developer command prompt:

```powershell
python export_cambio_cuda_weights.py cambio_az_results/model_100.json work/cambio_call100.bin
nvcc -O3 --fmad=false -arch=sm_86 -Xcompiler=/O2 cambio_cuda_study.cu -o work/cambio_cuda_study.exe
work/cambio_cuda_study.exe 1048576 892624713 work/cambio_call100.bin work/cuda_rules.csv 0
work/cambio_cuda_study.exe 1048576 1572362801 work/cambio_call100.bin work/cuda_hybrid.csv 1
python run_cambio_cuda_validation.py --output work
```

[GPU comparisons](cuda_study_effects.csv) · [Original simulator cross-check](cuda_study_cpu_summary.csv)

