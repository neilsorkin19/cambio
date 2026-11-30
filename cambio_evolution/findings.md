# What survived strategy selection

The winning strategy waited for both a low set and a convincing lead. It could call from the first turn, but its own adjusted score had to be at most 4 and its estimated lead at least 4. Its adjustment added 3 points per unknown card to the unknown card’s estimated value when deciding whether to call.

In the 360-seed holdout, the evolved strategy won 27.5% against baseline opponents, 27.8% against cautious opponents, and 23.9% against three evolved relatives. The original strategy won 23.6%, 23.3%, and 16.9% in the same seats, respectively. Across all three lineups, the evolved strategy gained 5.1 percentage points over baseline (95% paired interval +1.9 to +8.2).

## Which changes helped

In a new set of 500 matched games against a mixed table, the evolved strategy won 155 games, compared with 102 for the original. Resetting only the evolved calling rule to baseline cut its wins to 126. The paired difference was −5.8 percentage points (95% interval −10.4 to −1.4).

| Strategy in the same mixed seats | Game win rate | Resolved calls that failed |
|---|---:|---:|
| Evolved champion | 31.0% | 17.6% |
| Evolved play with original calling | 25.2% | 36.5% |
| Original strategy | 20.4% | 36.2% |

All 670 discretionary calls made by the evolved strategy came with a fully known set. With the original calling rule on the same playing strategy, 386 of 1,574 discretionary calls included an unidentified card. The practical lesson is to count the cards you actually know and treat unknown cards as a source of risk, especially when you have little evidence of a lead.

A second pass restored one calling parameter at a time. Raising the cap from 4 to 9 produced the largest change, from 31.0% wins to 27.4%, and pushed the failure rate to 32.4%. Its paired interval for win-rate change was −8.0 to +0.6 percentage points. Loosening the lead by 2, requiring turn 6, or removing the extra 3-point adjustment for unknown cards changed wins by at most 0.8 percentage points each. The low cap itself already screened out most unknown holdings.

The evolved bots increasingly preferred face-down draws and placed more value on peeks. Resetting the pickup threshold, own peek value, rival peek value, or late-match caution individually left win rates between 30.0% and 31.0%, with paired intervals spanning zero. These experiments favor the calling habit more clearly than any exact discard or peek rule.

## One matched replay

With seed 8380834778421036199, seat 2 held a known 3♥ and 4♠ on round 2, turn 11. The original calling rule called at 7 with an estimated rival best of 11.8. The final best opponent had 6, so seat 2 scored 17.

On the same deal, the evolved calling rule waited. Seat 3 eventually called, won the round with −1, and seat 2 scored 6. Seat 2 won that replay 80–84 over the runner-up. In the original-calling replay, seat 2 finished on 100. The change in timing also changed the rest of the game.
