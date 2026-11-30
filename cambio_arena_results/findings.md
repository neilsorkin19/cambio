# Cambio strategy results with placement memory

The experiment ran 14,800 full four-player games. The placement-memory rules applied in 11,300 games. The remaining 3,500 replayed the stronger opponent lineup with perfect placement for comparison. All styles shared the same memory rules within a game, the same reaction and reach timing, and the same rules.

| Style | Won in rotating lobbies | Won vs. three original bots | Won vs. stronger lineup |
|---|---:|---:|---:|
| Evolved champion | 31.5% | 32.0% | 30.4% |
| Second evolved style | 29.7% | 30.2% | 28.2% |
| Strict late matches | 29.0% | 27.0% | 24.6% |
| Favor early peeks | 28.0% | 27.4% | 23.2% |
| Evolved calls only | 27.2% | 26.6% | 23.6% |
| Low score alone | 25.0% | 26.4% | — |
| Adapt to the scoreboard | 24.8% | 25.8% | — |
| Use location clues | 24.3% | 26.2% | — |
| Take public red Kings | 23.2% | 26.6% | — |
| Earlier cautious | 22.7% | 26.0% | 19.0% |
| Original baseline | 21.3% | 23.6% | 19.6% |
| Early caller | 13.3% | 14.4% | — |

Every style played 600 rotating-lobby games and 500 matched seeds against three original bots. The seven styles tested against the stronger lineup each played another 500 matched seeds with placement memory and 500 with perfect placement.

## What held up

- The evolved champion beat the original baseline against both fixed lineups. Against the stronger lineup it gained 10.8 percentage points (95% paired interval +5.8 to +15.6). Its 2.2-point lead over the second evolved style has a paired interval spanning zero. In their 172 shared rotating games, the two evolved styles finished ahead of one another nearly equally often.
- Early calling was the weakest style in both tests it entered. It failed 53.5% of its resolved calls in rotating lobbies. The two evolved styles failed 22.9% and 21.1%. The old and evolved calling policies differ in several settings, so these numbers do not establish a precise score threshold.
- Strict late matching and favoring early peeks placed well in rotating lobbies. Against the stronger fixed lineup, the two add-ons differed from evolved calling alone by +1.0 and −0.4 percentage points, respectively. Both paired intervals span zero. The earlier same-state round replays provide more direct evidence for the tactics in their specific situations.
- The location-clue policy produced 26.2% against the three original bots, compared with 26.6% for evolved calls alone. The test did not show a gain from this specific way of resolving singleton clues and incorporating ambiguous cards into score estimates.

## What changed with imperfect placement

In the 1,800 mixed games, the model logged an average of 3.3 lost own-card placements and 4.6 lost opponent-card placements across all players per game. Players knew 58.5% of the occupied slots in their own set just before drawing. That percentage includes cards they had never peeked at.

Against the stronger lineup the champion won 24.6% with perfect placement and 30.4% with placement loss enabled for all four seats. The matched difference was +5.8 percentage points (95% paired interval +1.6 to +10.2). Its edge over the original bot grew by an estimated 5.4 points after the change, with an interval of −0.4 to +11.4. This one lineup cannot establish how widely the memory interaction transfers.

The strongest supported lesson is that the evolved calling style and play package still worked with some location forgetting. A small sample of human games would be needed to calibrate the retention assumptions.
