# CUDA self-play pilot

The RTX 3070 Laptop GPU completed 100 generations using 19,200 self-play matches and 614,400 arena games. Self-play produced 792,009 recorded decisions. Each generation ran 192 self-play matches and 1,536 paired deals in each of two lineups. Search used eight continuations per decision with an eight-turn horizon. Training made two passes over examples from up to six recent generations. Self-play, fitting, and arenas together took about 6 minutes and 46 seconds.

The starting player used the previous learned call checkpoint with rules for drawing and keeping. The challenger learned all three decisions. The champion changed at epochs 36, 49, and 85. Epoch 85 supplied the policy for generating the remaining self-play matches and ended as the champion.

## Fresh deals

Each lineup used 24,576 new paired deals. The hybrid table seated three copies of the starting hybrid. The mixed table seated that hybrid, a tighter caller, and an agent that favors a public red King after a call. Both focal players played their policies directly. The intervals use the paired win differences.

| Opponents | Starting hybrid wins | Epoch 85 wins | Change in win rate |
| --- | ---: | ---: | ---: |
| Three starting hybrids | 6,204 (25.24%) | 6,728 (27.38%) | +2.13 pp (95% CI +1.49 to +2.77) |
| Mixed table | 6,655 (27.08%) | 6,737 (27.41%) | +0.33 pp (95% CI −0.31 to +0.98) |

Search during play reduced the trained agent's match win rate at both budgets tested. With four continuations, wins fell from 389 to 139 on the hybrid table and from 451 to 140 on the mixed table across 1,536 deals per lineup. With 16 continuations on a 768-deal subset per lineup, the declines were smaller, at −5.21 percentage points (95% CI −8.82 to −1.60) and −10.16 points (−13.89 to −6.42). The default arena uses the trained policy directly. The search trains the network using round outcomes, while the arena measures the sole winner of a full match.

## Reproduce the pilot

After building the runner and installing the CUDA PyTorch build described in the [project README](../README.md#cuda-self-play-league), run:

```cmd
.venv\Scripts\python run_cambio_cuda_selfplay.py --output work/cuda-selfplay-100 --objective round --epochs 100 --games 192 --arena-games 1536 --simulations 8 --horizon 8 --fit-passes 2
```

The training seed was 72,465,131. Fresh direct evaluation used native arena seed 497,138,411 and the search comparison used 501,332,715. The small network sees hand summaries and score context from the acting player's perspective. Search estimates rival recall and compares two actions at the root through sampled continuations. Card targeting, powers, and matching remain rule decisions.
