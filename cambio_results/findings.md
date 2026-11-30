# Cambio simulation findings

## Scoring

The 1,000 four-player baseline games produced 7,437 rounds and 29,748 player-round scores. A game lasted 7.44 rounds on average, with a median of 7 and a 5th–95th percentile range of 6–9 rounds. Twenty-two games went to an extra round to break a tie for lowest.

| Score | Mean | Standard deviation | Median | 5th–95th percentile |
|---|---:|---:|---:|---:|
| Player’s round score, including penalties | 11.65 | 7.77 | 11 | 1–26 |
| Player’s final total | 86.62 | 20.00 | 89 | 50–114 |
| Winner’s final total | 67.16 | 16.31 | 68 | 39–92 |
| Winner’s margin over runner-up | 12.63 | 10.02 | 10 | 1–33 |

The variance of one player-round score was 60.4 points squared. In 30.2% of games, the winner finished within 5 points of the runner-up. Of 7,437 resolved calls, 2,243 failed, a 30.2% rate. Another 112 calls were canceled. The baseline produced 32,979 matches and 3,623 stack transfers.

## Opening cards

The analysis uses the two cards each player actually saw in the first round. “Round one lowest” includes ties. All four openings in each game were retained together when bootstrapping confidence intervals.

| Known opening | Sample | Lowest in round one | Won the full game |
|---|---:|---:|---:|
| −2 to 4 total points | 253 | 43.1% | 26.5% |
| 5 to 9 total points | 827 | 31.9% | 26.1% |
| 10 to 14 total points | 1,153 | 27.2% | 27.3% |
| 15 to 19 total points | 944 | 22.8% | 22.7% |
| 20 to 40 total points | 823 | 23.3% | 22.8% |
| At least one red King | 300 | 47.0% | 29.7% |
| At least one black King | 301 | 20.3% | 23.3% |
| Same-rank pair | 253 | 36.8% | 28.9% |

The low-total group was 19.8 percentage points more likely than the high-total group to score lowest in round one. Its 95% bootstrap interval was +12.7 to +26.7 points. By the end of the game the gap was 3.6 points, with a 95% interval of −2.5 to +9.6. The opening has a clearer effect on the first round than on the full game.

Among 195 non-King pairs with comparable non-pair openings at the same known point total, the pairs were 8.3 percentage points more likely to finish lowest in round one. This compares within each exact opening-point total, then averages using the distribution of scores in the matched pair group. The approximate whole-game bootstrap interval was +0.8 to +15.7 percentage points.

## Calling Cambio

Each row below uses the same 1,000 seeds, with the chosen seat facing three baseline opponents. Each alternate changed only the calling choices. Resolved failure rates exclude canceled calls and include the shared turn-60 fallback.

| Policy | Own estimate at most | Estimated lead at least | First eligible turn | Full-game win | Change versus baseline, with 95% paired interval |
|---|---:|---:|---:|---:|---:|
| Baseline | 9 | 2 | 6 | 25.2% | — |
| Early | 15 | 0 | 3 | 18.1% | −7.1 pp (−10.0 to −4.1) |
| Cautious | 6 | 4 | 9 | 27.6% | +2.4 pp (+0.1 to +4.8) |
| Score-only | 9 | Any | 6 | 23.4% | −1.8 pp (−2.8 to −0.9) |

The cautious strategy performed best in this comparison. Its resolved calls failed 18.5% of the time, versus 30.4% for the baseline focal seat and 48.5% for the early strategy. Waiting under the cautious rule also meant other players called more often. Its improvement is modest, and the comparison changes the own-score cap, lead requirement, and eligible turn together. It cannot establish the best setting of any one of those thresholds.

Among discretionary baseline calls with an estimated hand value above 3 through 6, 23.1% failed. With an estimate above 6 through 9, 38.5% failed. These describe the calls that the baseline chose to make. A conditional failure rate alone cannot tell you how the same player would have done by waiting.

## Two actual plays

- **Game 2, round 4.** Seat 2 privately saw the outgoing 9♥ while swapping in A♥. After the 9♥ went face up, Seats 3 and 4 reacted together. The random tie went to Seat 4, who played 9♠ second. Seat 3 then played 9♣ third and received K♥ from Seat 2. The “punishment” was worth −1, so the third match removed a 9 and added a red King.
- **Game 1, round 5.** Seat 2 called on turn 10 with a known 7-point set. After the other players’ final turns and Seat 2’s last turn, Seat 4 had 6. Seat 2’s 7 became 17. Seat 4 won the full game by a single point, with cumulative totals of 66, 103, 68, and 65 by seat.

Player facing decisions use estimates, perfect recall of observed cards, and zero reaction delay with random ties. The policy has no speculative grabs or feints. See the methodology for the full set of conventions and the exact reproduction commands.
