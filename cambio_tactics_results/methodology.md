# Cambio decision replays

The study simulates standalone rounds at zero cumulative scores. Four baseline players use perfect memory of observed cards, the same reach and reaction time, and the engine's random tie-breaks. A baseline rollout records the first naturally occurring opportunity of each type within each round. The study replays that round twice from the same seed, changing only that one decision. All future choices follow the baseline policy. Later events can differ because the decision can change the deck, information and call timing. The result is local to this opponent policy.

A public red King opportunity requires an occupied slot estimated to be worth at least four points. The first branch takes the King up and swaps into the baseline's slot. The second draws blind. A King loss is counted only when another match removes that card from the player's set before scoring.

The peek opportunity is a face-down draw of rank 7 through 9 while the player holds a known Jack, Queen or black King and has at least one unknown own slot. Known own matches of the drawn rank are excluded. The peek branch discards the draw and can activate its own-card peek. The swap branch puts the 7–9 into the slot of the highest known card. Outcomes include any gameplay consequences of the discarded ranks, including opponent matches.

The late-match opportunity is a known own positive-value card that would enter an opponent's discard sequence third or later. The attempt branch nominates it whenever that same match remains available on that turn. A simultaneous action can still remove the opportunity before it executes. The pass branch suppresses that selected nomination. Rank, known owner cards and the owner estimate are recorded before choosing. The owner estimate uses the highest card known to the taker, the mean estimate for unknown cards, and the baseline's uncertainty allowance. This is a rough estimate of what the owner might give, using no peek at their hidden cards. The realized punishment is shown only as a descriptive estimate in completed matches.

If your card is worth v and the owner transfers a card worth g, your own score changes by g−v, the owner's changes by −g, and your score relative to the owner changes by 2g−v. A transfer can lower your score and still help the stack owner by more points. The round-margin column measures your final score minus the lowest final rival score. Both margins and scores include any Cambio penalty. Ties count as lowest.

Each trial pairs two outcomes from the same initial seed and identical history up to the intervention. Tables report averages and percentile 95% confidence intervals from resampling the outcome pairs. “Opportunity rate” is the share of all baseline rounds that produced an eligible first opportunity for the reported group. These estimates cover outcomes through the end of the round.

Reproduce with `python cambio_tactics.py --rounds 10000 --workers 1`.
