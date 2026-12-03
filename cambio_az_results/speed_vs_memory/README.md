# Fast hands versus perfect memory

All four seats use the same rules plus learned-call policy. One player wins grabs when a legal match is ready, modeled with zero reaction and reach delay. They forget card locations at about 1.5 times the normal rate. The other player remembers every card location they have observed and takes 250 ms longer than usual to reach the pile. Their timing can still beat a standard opponent whose reach is longer.

## Shared table

Across 2,048 fresh deals, we played both seat assignments and kept two standard opponents at the table. In the resulting 4,096 games:

| Player | Match wins | Mean points behind winner | Contested grabs won per 100 table turns |
| --- | ---: | ---: | ---: |
| Fast with mild forgetting | **41.3%** | **13.7** | **3.83** |
| Slow with perfect recall | 15.3% | 27.8 | 0.14 |

The win share difference was **26.0 percentage points** (paired 95% interval +23.9 to +28.1). The two standard seats won the remaining 43.4% of games. The contest metric includes grabs that competed with a card power. A win counts as a zero-point deficit.

## Each player against three standard opponents

| Focal player | Match wins | Mean points behind winner |
| --- | ---: | ---: |
| Standard | 26.3% | 21.2 |
| Fast with mild forgetting | 43.0% | 13.1 |
| Slow with perfect recall | 17.4% | 26.6 |
| Fast with perfect recall | 47.5% | 11.6 |
| Slow with mild forgetting | 14.1% | 29.4 |

There were 2,048 matches per row on the same deals, and 14,336 matches across the full experiment. Better memory helped at both speeds. The extreme speed advantage was larger than the memory edge in this setup. A player can only enter a race when their policy sees a legal match. Perfect recall retains observed cards throughout the round.

The simulation assigns an extreme fast setting and one specific slower setting. These results compare those two settings in the full Python timing model. They do not estimate the effect of a typical difference between human players.

```powershell
python run_reaction_memory.py --output work/speed-vs-memory
```

[Paired results](summary.csv) · [Recovering from worse memory](../elite_memory/README.md)

