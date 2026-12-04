# One hour of CUDA self-play

The RTX 3070 Laptop GPU continued the 100-epoch pilot for one hour. The original run resumed at epoch 100 with checkpoint 85 as champion. After about 36 minutes, a second run started from checkpoint 85, shared the GPU for the rest of the hour, and used more varied self-play opponents. Each new contender in this second run started from the current champion. Contenders that cleared the usual promotion gate also had to qualify against the starting checkpoint on fresh deals.

| Run | Additional epochs | Self-play matches | Recorded decisions | Arena matches | Promotions | Final champion |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Original | 862 | 165,504 | 6,327,092 | 5,296,128 | 29 | Epoch 911 |
| Guarded | 225 | 43,200 | 1,526,907 | 1,413,120 | 0 | Epoch 85 |
| Combined | 1,087 | 208,704 | 7,853,999 | 6,709,248 | 29 | |

There were zero invalid games. The guarded run evaluated five contenders at the second promotion gate and rejected all five.

## Fixed benchmark during training

The same 6,144 paired deals per lineup were used to follow selected checkpoints against checkpoint 85. At the end of the hour, checkpoint 911 was down 0.94 percentage points against three copies of checkpoint 85 (paired 95% interval −2.21 to +0.32) and down 3.42 points on the mixed table (−4.71 to −2.12). Internal promotions tracked results against the changing incumbent. The fixed reference exposed the loss on the mixed table.

![Fixed checkpoint benchmark with paired intervals](cuda_selfplay_hour_curve.png)

## Fresh CUDA league

The final test used 24,576 matches per opponent in two-seat versus two-seat games, including a mirror of checkpoint 911. The mixed tournament used all four-agent lineups, all clockwise arrangements, rotating seats, and two recall settings. It played 95,040 matches, with each agent seated in 31,680.

| Opponent | Checkpoint 911 side wins | Two-seat team win rate |
| --- | ---: | ---: |
| Starting hybrid | 11,783 | 47.95% |
| Checkpoint 85 | 12,193 | 49.61% |
| Self mirror | 12,342 | 50.22% |
| Checkpoint 909 | 12,257 | 49.87% |
| Tight caller | 12,141 | 49.40% |
| Late red King | 12,078 | 49.15% |
| Standard rules | 12,274 | 49.94% |
| Greedy card values | 16,502 | 67.15% |
| Random binary decisions | 21,675 | 88.20% |
| Call immediately | 16,741 | 68.12% |
| Wait to call | 12,090 | 49.19% |
| Protect match lead | 12,287 | 50.00% |

The starting hybrid ranked first in the mixed tournament (10,192 wins, 32.17%). Checkpoint 85 was second (9,925 wins, 31.33%), and checkpoint 911 was eighth (9,183 wins, 28.99%). Checkpoint 911's head-to-head comparison with checkpoint 85 was within the 95% sampling interval for an even matchup (48.99% to 50.24%).

## Original timed engine

Each model took the same focal seat on 3,072 fresh deals against the missed-match clue reader, repeat-evolved policy, and scoreboard policy. The test rotated the focal seat and balanced the physical and forgetful tables.

| Focal policy | Wins | Win rate |
| --- | ---: | ---: |
| Checkpoint 85 | 871 | 28.35% |
| Starting hybrid | 822 | 26.76% |
| Checkpoint 911 | 728 | 23.70% |

Checkpoint 911 trailed checkpoint 85 by 4.65 percentage points (paired 95% interval −6.69 to −2.62). Checkpoint 85 led the starting hybrid by 1.60 points (−0.46 to +3.65). Checkpoint 85 remains the strongest learned checkpoint supported by this timed comparison.

## Run configuration

The original continuation used the pilot's settings of 192 self-play matches, eight simulated continuations, an eight-turn horizon, and 1,536 paired arena deals per lineup per epoch. It used two fitting passes and skipped the two seed blocks reserved for the earlier pilot's holdout checks. The guarded line used the same game counts and search settings with three fitting passes, the expanded league, and seed 72,515,131. It started from the all-head checkpoint 85. The fixed diagnostic used seed 73,315,131, and the independent final league used seed 72,865,131.

The original pilot champion is [checkpoint 85](cuda_selfplay_champion.json). The one-hour original-line champion is [checkpoint 911](cuda_selfplay_hour_checkpoint.json). The wider league used the trained networks directly. See the [complete counts and intervals](cuda_selfplay_hour_summary.json) and the [project README](../README.md#cuda-self-play-league) for build and run commands.
