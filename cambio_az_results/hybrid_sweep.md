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

## Halfway results

The first 102,400 games are complete. The [halfway summary](hybrid_sweep_halfway.csv) includes 5,120 deals per policy and lineup. All configurations are continuing to the originally planned sample size.
