# Opponent-aware Cambio challenger

All challenger instances read the information view of the acting player. They keep no private memory of actions across turns. The deck, seat placement memory, physical reach, and reaction mechanics come from the shared round engine and table setting.

## Calling changes

The calls-only challenger leaves draw choice, exchanges, powers, matches, and punishments with the strongest evolved rules policy. For Cambio, it draws 32 deterministic samples of unseen physical cards without replacement and allocates them to the occupied unknown slots. It combines these samples with known card scores. A small adjustment for likely improvement on opponents' final turns makes estimated chances more conservative. The player calls in normal play when its own estimated total is at most 7.5 and at least 28 of the 32 samples put it tied for lowest or outright lowest. The inherited turn-60 fallback remains.

When the scoreboard is close to 100, the challenger also adds simulated round scores and the failed-call penalty to the cumulative totals. It can call if at least 24 samples end the game with it as outright winner and at most three samples end the game with it behind someone. Conversely, it delays when at least 20 samples end the game while it trails. This is a simplified estimate of the endgame. It samples unknown values and uses a fixed opponent-improvement adjustment for the final turns.

The round-only ablation keeps the ordinary call estimate and removes the scoreboard logic. The finish-only ablation keeps the teacher call and applies the two scoreboard overrides near 100.

## Tactical changes

The tactical challenger estimates an opponent's punishment card as the expected largest of known expensive cards and one or two plausible hidden choices. It values a late match according to both its own score impact and the advantage it gives the stack owner. It weights a rival's score more heavily when that rival has a lower projected cumulative total. The same weighting ranks swap targets. On a neighbor's stack, a third-party transfer is only considered if the expected harm to the target outweighs the benefit to the owner. The combined challenger adds the sampled calling change to these tactics.

## Benchmarks

Each condition uses the same first deal, seed, focal seat, and three fixed opponents. The opponents are the evolved rules policy, neural model, and imitation model. Other actions after the first changed decision may send each replay down a different path. The instant setting has equal reaction and reach times. The physical setting uses a shared reaction, reach, and forgetting distribution with seat-dependent travel. The seat is matched across policies. Both settings use the reference placement-memory decay.

The exploratory screen uses 120 fixtures per table. The second test uses 420 new instant-deal fixtures with the teacher, the calls-only challenger, and its two ablations. Intervals bootstrap paired games. They measure variability in these lineups and seeds.
