# Hybrid policy tournament

Ten focal policies play the same 10,240 deals in each of two four-player lineups, for 204,800 games. The standard lineup includes the earlier league champion, evolved rules, and scoreboard player. The second lineup uses the learned-call hybrid in place of the evolved rules. Both split their deals equally between physical and forgetful tables and rotate seats.

The comparison includes the evolved rules, all three network decisions, and three policies that delegate one decision at a time (draw, keep, or call). The five call gates require agreement, accept either policy's call, or delegate to the network only while ahead by at least 10 points, when any player reaches 80 cumulative points, or when the player has at least one unknown card. The existing forced call at turn 60 applies throughout. The checkpoint and gate thresholds are fixed before tournament play.

```powershell
python run_cambio_hybrid_sweep.py --output work/hybrid-sweep-10x
```

Run the same command with `--resume` to continue from saved game batches. The summary includes paired differences against both the evolved rules and the learned-call hybrid.

## CUDA gameplay probe

`bench_cambio_cuda.cu` runs the same simplified match simulation on a batch of GPU threads and native CPU workers. From a Visual Studio developer command prompt with the CUDA toolkit on PATH:

```powershell
nvcc -O3 -arch=sm_86 -Xcompiler=/O2 bench_cambio_cuda.cu -o work/cambio_cuda_probe.exe
work/cambio_cuda_probe.exe 131072 12
```

The probe includes shuffling, private card knowledge, swaps, calling, penalties, and multi-round scoring. It omits powers, grabs, and neural inference. The full-policy tournament uses the existing CPU simulator.

## Final results

Each entry uses 10,240 games. The win rate refers to the one focal seat. The shared deal schedule supports paired comparisons.

| Policy | Standard lineup | Lineup with hybrid |
| --- | ---: | ---: |
| Evolved rules | 26.35% | 24.39% |
| Network for all three decisions | 21.98% | 20.78% |
| Network only for draw source | 27.29% | 25.08% |
| Network only for keeping cards | 18.66% | 17.28% |
| Network only for calling | 29.22% | 28.64% |
| Call if both agree | 27.15% | 26.44% |
| Call if either says yes | 28.48% | 26.78% |
| Network calls when ahead by 10+ | 26.73% | 24.75% |
| Network calls when someone reaches 80 | 27.31% | 25.19% |
| Network calls with an unknown own card | 27.47% | 25.71% |

The learned call policy improved on the rules by **2.87 percentage points** in the standard lineup (paired 95% interval +1.84 to +3.90) and **4.25 points** with a hybrid opponent (+3.16 to +5.32). It beat the rules separately on physical and forgetful tables in both lineups. Applying the network only when a player was ahead, when the match was near its end, or when a player had an unknown card preserved less of the gain.

The network's draw decision gained 0.95 points in the standard lineup and 0.68 in the lineup with the hybrid. The latter interval includes zero. Using the network for the keep decision lost more than seven points in both. Calling when either policy said yes improved on the rules in both lineups. Requiring agreement cut failed calls but scored below the learned call policy in both. These variants use one trained checkpoint and fixed gate thresholds. The reported intervals measure variation across deals.

In the standard lineup, the learned policy called in 15.2% of rounds and failed in 19.6% of its calls. The rules called in 25.8% of rounds and failed in 23.2% of calls. The either-policy caller called more often than the rules (28.4% of rounds) and still won more games.

## CUDA result

After the tournament, three runs of 1,048,576 simplified matches each produced identical CPU and GPU winners. Median times were 0.119 seconds on the RTX 3070 and 0.596 seconds on 12 native CPU workers, about **5× faster** for the CUDA probe. GPU time includes the result copy. The full tournament uses the complete CPU engine.

[Paired results by table](hybrid_sweep_summary.csv)
