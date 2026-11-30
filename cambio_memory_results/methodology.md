# Cambio memory experiment

## Memory model

The parameter p is the probability of retaining a known card's identity and position at each turn boundary. The probability of forgetting is 1−p. Each player's probability applies independently to every remembered card in any set and to remembered cards buried in the discard pile. A turn is a draw anywhere at the table. The first draw takes place immediately after the opening peeks, without a decay step.

A forgotten card becomes an unknown card. A later peek restores the identity and position just seen. Publicly revealed cards and visible reveals from the discard pile refresh all watchers' knowledge. A blind move can carry forward an identity that a player already remembers. The current top discard is visible. A remembered buried discard informs the estimate of which cards remain, and a reshuffle clears knowledge of discard positions. The model has no false memories and no deliberate wrong grabs.

At p=0.90, an unrefreshed card stays known after four turns with probability 0.90⁴, or 65.61%. That setting is a useful scenario. It is not calibrated against measured human recall.

## Comparisons

The experiment reuses the 1,000 seeds, first-round deals, first starters, and focal seats from the perfect-memory experiment. It runs 14 conditions for 14,000 complete games.

- Seven equal-memory tables at p=0.50, 0.60, 0.70, 0.80, 0.90, 0.95, and 1.00.
- Six mixed tables with a focal player at each imperfect setting against three perfect-memory opponents.
- One reverse matchup with perfect focal recall against three opponents at p=0.90.

The engine uses a separate memory random stream per seat. Decks and reactions use their previous streams. Identical seeds match the opening deal and starter. The game can diverge after a memory-driven decision, including later deals if reshuffles diverge. The p=1.00 condition reproduces every original game total by seat.

All seats use the previous baseline choice policy and zero reaction delay with random resolution of simultaneous actions. The baseline calls Cambio at an estimated score of 9 or less and a lead of at least 2, starting at turn 6. It calls at turn 60 if no one has called. That fallback is a bot strategy, separate from the house rules. The study holds strategies fixed, so the outcomes measure the effect of memory under that specific policy.

Win-rate intervals resample whole seeds. Paired differences use the same resampled seeds in both conditions. Scores and turn totals are pooled by round. A share of known own slots is measured before each draw, with occupied slots as the denominator. A match rate is normalized by draws. Opening groups use the two privately peeked cards from round one and count ties as lowest. CSV seat numbers start at zero.

## Reproduce

Run these commands from the package directory with Python, NumPy, and Matplotlib installed.

```sh
python cambio_memory.py --seeds cambio_results/games.csv
python cambio_memory_charts.py
```

The engine checks 52-card conservation at the end of each round. A direct smoke check verified independent memory loss, continued visibility of the top discard, forgetting of a buried discard, and restoration of a forgotten card by a private peek.
