# Public knowledge and missed-match study

## Matched tournament

Each policy played 4,096 full matches against the same three evolved opponents. The focal seat was balanced across all four seats, and each arm replayed identical seeded fixtures at the physical table with its ordinary memory model. The table below reports the share of match wins and the change from the evolved focal policy. Confidence intervals are paired bootstrap intervals over matches.

| Focal policy | Wins | Win rate | Change vs. evolved | Mean final score |
| --- | ---: | ---: | ---: | ---: |
| Evolved | 1,113 | 27.17% | — | 83.89 |
| Exposure tie-break | 1,073 | 26.20% | −0.98 pp [−2.34, +0.37] | 84.20 |
| Missed-match evidence | 1,391 | 33.96% | +6.79 pp [+5.05, +8.40] | 81.14 |
| Combined | 1,369 | 33.42% | +6.25 pp [+4.57, +7.89] | 81.05 |

The missed-match arm performed best in this matchup. The combined policy did not show an additional win-rate gain over missed-match evidence alone: its paired difference was −0.54 points [−1.71, +0.63]. Mean final score also improved by 2.74 points for missed-match evidence and 2.84 points for the combined policy relative to evolved.

The policies used the same calling thresholds. Failed-call rates ranged from 23.7% to 24.2%, and matches lasted about 10.8 rounds on average. These results support testing missed-match memory further, but they do not establish that exposure tie-breaking helps or that the advantage transfers to a different opponent pool.

## What the clue means

A clean, single-card match window can leave a soft clue. If a card holder had seen their current card and nobody matched a newly discarded rank, the policy lowers the weight of that rank for the holder's card. It assigns the rank 35% of its usual weight. The rank stays possible because a player may forget, pass, or act too slowly.

Exposure and identity are separate. The policy knows who had a chance to see a card, but it does not learn the privately peeked rank. It can combine that exposure history with public missed-match clues when choosing an unknown swap target.

## Guided replay

The GitHub Pages replay `Knowledge-aware Jack chain` uses seed 4208 with Jules using the combined strategy. Its key moments show:

- Jules choosing Maya's unpeeked third slot over her two opening cards.
- Maya matching her known J♠ and Jules matching the J♣ he tracked into her hand. The updated captions explain why only the second match triggers a face-down gift.
- Jules later using clean no-match clues for 8, 9, and Queen to choose Maya's second slot for a Jack exchange. The evolved policy would pass in this exact state. Reveal all shows that the moved card was a 3♠ and that Maya received a 3♥.
- The opening punishment happens to return Maya's hidden 5♥. The replay explains that this was a tie-break among unknown cards, not a deliberate return of a known card.

## Reproduce

```sh
python cambio_knowledge_results/evaluate.py --games 4096 --workers 8
```

The full per-match rows are in [matched_games.csv](matched_games.csv), and machine-readable estimates are in [summary.json](summary.json).
