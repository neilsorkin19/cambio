# What a learned calling policy changed

The counterfactual caller won 140 of 500 new matched games, compared with 129 for the evolved control. The paired difference was +2.2 percentage points, with a 95% interval of −2.6 to +6.6 points. That leaves its advantage unresolved. The candidate called less often, had a higher failure share (33.2% versus 26.4%), and finished with a higher average cumulative score (87.4 versus 85.0). Its objective and the game evaluated the chance of finishing first.

| Held-out table | Candidate win share | Change from evolved | Paired 95% interval |
|---|---:|---:|---:|
| Physical with ordinary placement forgetting | 31.2% | +3.2 pp | −2.1 to +8.8 pp |
| Physical with more placement forgetting | 18.4% | −0.8 pp | −8.8 to +7.2 pp |
| Combined | 28.0% | +2.2 pp | −2.6 to +6.6 pp |

## What to remember when calling

Near the threshold, estimate how the **whole scoreboard** will look after one more turn each. In a separate 96-game diagnostic sample, the call branch reduced projected win utility by an average of 16.6 points on a 0–100 scale when it appeared someone would hit 100 and the caller's projected lead was between 0 and 15. The 120 sampled states gave a game-clustered interval of 5.3 to 28.3 points lost. That utility is an actual win indicator for completed branches and a forecast elsewhere.

Early in a game, a fully known 6-point or better hand still averaged a 2.5-point forecast reduction from calling immediately across the sampled states. The implication for a player is to check the nearest rival's set size, your remaining chance to improve, and how many final turns they get. An attractive low number on your own side of the table only answers one part of the decision.

The comparison holds opponents and ordinary continuation play fixed. The training forecast smooths remaining rounds rather than simulating a full game for every candidate action. See the data for group sizes and uncertainty.

### Two replays near 100

- **A lead with room to absorb risk.** With cumulative totals of 62, 65, 89 and 75, the leading seat had a known Ace and one unknown card. Its estimate put it 21.9 points ahead overall. The model called on turn six, won that round on 7, and eventually won the game on 77. On the same deal the evolved policy waited, and that seat finished second on 80.
- **A narrow lead and an unseen card.** With cumulative totals of 92, 49, 56 and 74, Seat 3 had one unknown card and an estimated 5.3-point lead overall. It called on turn five, finished the round on 30 including the failed-call penalty, and lost when Seat 1 crossed 100. Its evolved counterpart waited on the same deal and eventually won on 58.

These are illustrative branches from the held-out games. The learned caller made both decisions, which is one reason the average result matters more than a selected replay.
