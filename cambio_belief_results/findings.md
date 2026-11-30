# Belief-sampled calling against three strong opponents

The calls-only policy finished the 120-game exploratory screens ahead of the evolved teacher by 8.3 percentage points at the instant table and 4.2 points at the physical table. The tactical-only changes performed closer to the evolved teacher. This prompted a fresh instant-only holdout with separate calling ablations.

| Calling policy | Wins in 420 fresh games | Change in win rate vs. teacher, paired 95% interval |
|---|---:|---:|
| Evolved teacher | 113 (26.9%) | — |
| Sample round and scoreboard | 121 (28.8%) | +1.9 percentage points (−3.3 to +6.9) |
| Sample round, keep scoreboard logic off | 121 (28.8%) | +1.9 percentage points (−3.1 to +6.7) |
| Add scoreboard overrides to teacher | 109 (26.0%) | −1.0 percentage points (−2.6 to +0.7) |

The held-out results leave open whether either policy improves the win rate. The ordinary round-confidence rule reproduced the full sampler’s wins without its scoreboard override. Its mean deficit to the best opposing score also fell by 1.6 points, with a paired interval from a 3.4-point improvement to a 0.3-point worsening.

One way to apply the idea at the table is to count how many unknown cards everyone still has. A known seven points may be strong when three opponents have four cards each. That same seven is less safe once a rival has only an ace and one unknown. The simulator drew 32 hidden-card samples consistent with observed cards before calling. Human players can make the same comparison roughly by counting slots and retaining values they have seen.
