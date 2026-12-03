# How to lose by less with slightly worse recall

The experiment used the strongest validated learned-call hybrid in the repository. The neural checkpoint decides when to call Cambio. The evolved rules handle the other moves. The primary lineup uses that hybrid in every seat. The alternate lineup mixes in the previously tested “either policy can call” and “use the network with an unknown card” gates.

## 5,242,880 matched CUDA games

There were 262,144 deals per policy in each of two lineups. The focal player's per-card forgetting risk increased by 50% while the opponents' settings stayed at their normal level. Scores below average the two lineups.

| Focal policy | Average points behind the winner | Loss by 15 or more | Win rate |
| --- | ---: | ---: | ---: |
| Equal recall | 20.13 | 51.9% | 25.14% |
| Slightly worse recall | 20.98 | 53.7% | 23.79% |
| Worse recall, use low draws on unknown slots | 18.02 | 47.0% | 29.48% |
| Worse recall, recover card locations by elimination | 20.21 | 52.1% | 24.95% |
| Worse recall, combine both | 17.29 | 45.4% | 30.80% |
| Worse recall, combine both and take more 7–9 peeks | 17.13 | 44.9% | 31.24% |
| Equal recall with the same three tactics | 16.62 | 43.7% | 32.33% |

A win counts as a zero-point deficit. The two main tactics also saved 3.56 points across the 324,023 matched deals the player lost both ways. This compares the same deals, including both outcomes for each deal. When both equal and worse recall players had the same three tactics, the memory disadvantage still cost about half a point of average deficit.

## What to do at the table

**Spend small upgrades on certainty.** When you draw an ace through 4, check for a known match first. If you would keep the draw and the estimated unknown slot is within about four points of your best known replacement, swap the unknown. The tighter two-point rule helped too. The four-point rule helped more in both lineups.

**Recover exact locations by elimination.** A remembered Queen could be in either of two slots. If one is revealed to be a 3 and you know the cards have stayed put, you know where the Queen is. Track the possibilities when cards move. This is the information the recovery policy uses.

**Treat an extra peek as a smaller improvement.** Using a 7–9 peek instead of replacing a known face card helped incrementally. The first two tactics recovered most of the deficit.

## Original Python simulator

The independent check ran 12,288 complete matches on 2,048 fresh deals per policy. It used the four learned-call hybrids and the original physical reaction model with retained location clues. The per-turn retention probability for the focal seat was raised to the 1.5 power. That takes own-card retention over a four-draw rotation from 99% to about 98.5% on the physical table. Both physical and forgetful tables were included.

Average deficit rose from 21.15 to 22.77 with worse memory. Choosing unknown slots reduced it to 19.57 (paired change −3.20 points, 95% interval −4.21 to −2.19). Combining the low swap and elimination reduced it to 17.98 (−4.79, interval −5.84 to −3.74). On the 1,174 deals lost with or without that combination, the player lost by 3.75 fewer points. Adding the extra peek reduced average deficit further to 17.89. The Python estimates differ in size from the CUDA estimates.

The replay is a chosen deal where both playthroughs still lost. In round 5, seat 3 drew a 3♠ and could replace a known 6♦ or an unknown slot estimated at 5.8. The unknown was a 7♣. The overall match deficit fell from 23 to 18 points. The two playthroughs diverged after the swap, so the final five-point difference belongs to the resulting game paths.

## Scope and reproduction

The agents are strong under the repository's tests. Optimal play has not been established. The CUDA model approximates timing and memory, with remembered-location constraints for the focal recovery policy. Its neural inputs omit unplaced-clue counts uniformly across players. The native CPU and GPU agreed on every checked fixture, and the GPU engine checks card conservation after each round. The independent Python runs test the tactics using the full timing and observation model.

```powershell
python export_cambio_cuda_weights.py cambio_az_results/model_100.json work/call100.bin
nvcc -O3 --fmad=false -arch=sm_86 -Xcompiler=/O2 run_cambio_elite_cuda.cu -o work/elite_cuda.exe
work/elite_cuda.exe 262144 88213611 work/call100.bin work/gpu_all_hybrid.csv 0
work/elite_cuda.exe 262144 331846009 work/call100.bin work/gpu_mixed_hybrid.csv 1
python run_elite_memory.py --output work/elite-memory
```

[Same-policy GPU results](gpu_all_hybrid.csv) · [Mixed hybrid GPU results](gpu_mixed_hybrid.csv) · [Python results](python_summary.csv) · [Replay data](example.json)

